"""
关系抽取器（Day 27）
=====================

用 LLM 从文本中抽取实体间的关系三元组：(头实体, 关系, 尾实体)

例子：
    文本：「HNSW 索引被 pgvector 使用，用于加速向量检索」
    三元组：
        (pgvector, USES, HNSW)
        (HNSW, ACCELERATES, 向量检索)

关系类型（预定义，LLM 从中选择）：
    USES        : A 使用 B（工具关系）
    IS_A        : A 是 B 的一种（分类关系）
    PART_OF     : A 是 B 的一部分（组合关系）
    DEPENDS_ON  : A 依赖 B（依赖关系）
    IMPLEMENTS  : A 实现了 B（实现关系）
    RELATED_TO  : A 和 B 相关（弱关系，兜底）
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

RELATION_TYPES = ["USES", "IS_A", "PART_OF", "DEPENDS_ON", "IMPLEMENTS", "RELATED_TO"]

_RELATION_PROMPT = """\
从以下文本中抽取实体间的技术关系三元组。
关系类型只能是：{relation_types}。

返回 JSON 数组，每个元素格式：
{{"head": "实体A", "relation": "关系类型", "tail": "实体B"}}

只抽取有明确技术关联的三元组，忽略模糊关系。
最多返回 10 个三元组。直接返回 JSON 数组。

文本：{text}"""


@dataclass
class Relation:
    """关系三元组。"""

    head: str       # 头实体（对应 Entity.id）
    relation: str   # 关系类型（USES / IS_A / PART_OF 等）
    tail: str       # 尾实体
    chunk_id: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class RelationExtractor:
    """基于 LLM 的关系三元组抽取器。"""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def extract(
        self,
        text: str,
        entities: list[str] | None = None,
        chunk_id: int | None = None,
    ) -> list[Relation]:
        """从 text 抽取关系三元组。

        Args:
            text     : 待分析文本
            entities : 已知实体列表（可以引导 LLM 聚焦在这些实体上）
            chunk_id : 来源 chunk（用于溯源）
        """
        try:
            resp = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": _RELATION_PROMPT.format(
                            relation_types=", ".join(RELATION_TYPES),
                            text=text[:3000],
                        ),
                    }
                ],
                temperature=0,
                max_tokens=800,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                triple_list = next(
                    (v for v in parsed.values() if isinstance(v, list)), []
                )
            else:
                triple_list = parsed

            relations: list[Relation] = []
            for item in triple_list:
                if not isinstance(item, dict):
                    continue
                head = item.get("head", "").strip().lower().replace(" ", "_")
                tail = item.get("tail", "").strip().lower().replace(" ", "_")
                rel = item.get("relation", "RELATED_TO").upper()
                if rel not in RELATION_TYPES:
                    rel = "RELATED_TO"
                if head and tail:
                    relations.append(
                        Relation(head=head, relation=rel, tail=tail, chunk_id=chunk_id)
                    )
            return relations

        except Exception as e:  # noqa: BLE001
            logger.warning("[relation_extractor] 抽取失败 %s", e)
            return []
