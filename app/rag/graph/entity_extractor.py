"""
实体抽取器（Day 27）
=====================

双路实体抽取：
    1. spaCy NER（快，英文强）：人名/地名/组织/产品/技术
    2. LLM 抽取（准，中文强）：技术概念/算法/框架/专有名词

生产中两路结果合并去重（相同实体 + 类型）。
spaCy 路可离线运行（无 API 成本），LLM 路作为增强。

依赖：
    spaCy：pip install spacy && python -m spacy download en_core_web_sm
    （中文模型：python -m spacy download zh_core_web_sm）
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# spaCy 按需 import（未安装时降级到 LLM-only）
try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:  # noqa: BLE001
    _SPACY_AVAILABLE = False
    _NLP = None
    logger.info("[entity_extractor] spaCy 模型未安装，仅用 LLM 抽取")


@dataclass
class Entity:
    """实体节点。

    id        : 唯一标识（归一化文本，如 "pgvector"）
    name      : 显示名（原始抽取文本）
    type      : 实体类型（TECH / PERSON / ORG / CONCEPT / OTHER）
    chunk_ids : 出现的 chunk id 列表（用于图-向量链接）
    meta      : 额外属性（source / confidence 等）
    """

    id: str
    name: str
    type: str = "OTHER"
    chunk_ids: list[int] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


_LLM_ENTITY_PROMPT = """\
从以下文本中抽取技术实体（算法/框架/工具/概念/模型名称等）。
返回 JSON 数组，每个元素包含 name（实体名）和 type（TECH/CONCEPT/PERSON/ORG/OTHER）。
只抽取有明确技术含义的实体，忽略通用词汇。
直接返回 JSON 数组，不要其他文字。

文本：{text}"""


class EntityExtractor:
    """双路实体抽取器（spaCy + LLM）。"""

    def __init__(self, use_llm: bool = True, model: str = "gpt-4o-mini") -> None:
        self.use_llm = use_llm
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    def _extract_with_spacy(self, text: str) -> list[dict[str, str]]:
        """spaCy NER 抽取（同步，CPU）。"""
        if not _SPACY_AVAILABLE or _NLP is None:
            return []
        doc = _NLP(text[:5000])  # spaCy 限制处理长度

        # spaCy 标签映射到我们的类型
        type_map = {
            "ORG": "ORG",
            "PRODUCT": "TECH",
            "GPE": "ORG",
            "PERSON": "PERSON",
            "WORK_OF_ART": "CONCEPT",
        }
        entities = []
        for ent in doc.ents:
            ent_type = type_map.get(ent.label_, "OTHER")
            entities.append({"name": ent.text.strip(), "type": ent_type})
        return entities

    async def _extract_with_llm(self, text: str) -> list[dict[str, str]]:
        """LLM 实体抽取（异步）。"""
        if not self.use_llm:
            return []
        try:
            resp = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "user", "content": _LLM_ENTITY_PROMPT.format(text=text[:3000])},
                ],
                temperature=0,
                max_tokens=500,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
            parsed = json.loads(raw)
            # 支持 {"entities": [...]} 或直接 [...]
            if isinstance(parsed, dict):
                entities = next(
                    (v for v in parsed.values() if isinstance(v, list)), []
                )
            else:
                entities = parsed
            return [e for e in entities if isinstance(e, dict) and "name" in e]
        except Exception as e:  # noqa: BLE001
            logger.warning("[entity_extractor] LLM 抽取失败 %s", e)
            return []

    async def extract(
        self,
        text: str,
        chunk_id: int | None = None,
    ) -> list[Entity]:
        """从 text 抽取实体，合并 spaCy + LLM 结果。"""
        spacy_entities = self._extract_with_spacy(text)
        llm_entities = await self._extract_with_llm(text)

        # 合并去重（按归一化 name）
        seen: dict[str, Entity] = {}
        for raw in spacy_entities + llm_entities:
            name = raw.get("name", "").strip()
            if not name or len(name) < 2:
                continue
            entity_id = name.lower().replace(" ", "_")
            if entity_id not in seen:
                seen[entity_id] = Entity(
                    id=entity_id,
                    name=name,
                    type=raw.get("type", "OTHER"),
                    chunk_ids=[chunk_id] if chunk_id is not None else [],
                )
            elif chunk_id is not None and chunk_id not in seen[entity_id].chunk_ids:
                seen[entity_id].chunk_ids.append(chunk_id)

        return list(seen.values())
