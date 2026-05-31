"""
LLM Reranker（降级路）（Day 26）
==================================

用 GPT-4o-mini 对每个 (query, chunk) 对打「相关性分数」（0-10）。
每次调用是一个 LLM batch 推理（用 JSON mode），把所有候选一次性发给 LLM。

优点：不需要本地模型，任何环境都能跑。
缺点：
    - 成本高：每 chunk 约 200~400 tokens，50 个候选 = ~10k tokens/次
    - 延迟高：LLM 推理 ~500ms，比本地 Cross-Encoder 慢 3-5 倍
    - 一致性差：LLM 分数有随机性（temperature=0 时较稳定）

生产中 LLM Reranker 作为「兜底降级」而非主路：
    RERANKER_MODE=local  → 首选 LocalCrossEncoderReranker
    RERANKER_MODE=llm    → 强制 LLM Reranker
    RERANKER_MODE=off    → 不精排（直接返回第一阶段结果）
"""
from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.retrievers.base import RetrievedChunk
from app.rag.rerankers.base import BaseReranker, RankedChunk

logger = logging.getLogger(__name__)

_RERANK_PROMPT = """\
你是一个相关性评估专家。给定检索 query 和一组候选文档片段，对每个片段打分（0-10 整数，10 最相关）。

Query：{query}

候选片段（JSON 格式，id 是编号，content 是内容）：
{chunks_json}

返回 JSON 数组，格式：[{{"id": 0, "score": 8}}, {{"id": 1, "score": 3}}, ...]
按 id 顺序返回所有候选的分数。"""


class LLMReranker(BaseReranker):
    """基于 LLM 的 Reranker（降级路）。"""

    name = "llm_reranker"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RankedChunk]:
        if not chunks:
            return []

        # 构建候选列表 JSON
        chunks_json = json.dumps(
            [{"id": i, "content": c.content[:500]} for i, c in enumerate(chunks)],
            ensure_ascii=False,
            indent=2,
        )

        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": _RERANK_PROMPT.format(
                        query=query, chunks_json=chunks_json
                    ),
                }
            ],
            temperature=0,
            max_tokens=len(chunks) * 30 + 100,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content.strip()
        # LLM 可能返回 {"results": [...]} 或直接 [...]
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                # 找列表字段
                score_list = next(
                    (v for v in parsed.values() if isinstance(v, list)), []
                )
            else:
                score_list = parsed
        except (json.JSONDecodeError, StopIteration):
            logger.warning("[llm_reranker] JSON 解析失败，回退分数全 0")
            score_list = []

        # 建立 id → score 映射（缺失的默认 0）
        score_map: dict[int, float] = {}
        for item in score_list:
            if isinstance(item, dict) and "id" in item and "score" in item:
                score_map[int(item["id"])] = float(item["score"]) / 10.0  # 归一化到 [0,1]

        scored: list[tuple[RetrievedChunk, float]] = [
            (chunk, score_map.get(i, 0.0)) for i, chunk in enumerate(chunks)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            scored = scored[:top_k]

        return [
            RankedChunk.from_retrieved(chunk, score, rank_idx)
            for rank_idx, (chunk, score) in enumerate(scored, start=1)
        ]
