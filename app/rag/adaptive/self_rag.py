"""
Self-RAG（Self-Reflective RAG）（Day 29）
==========================================

论文：Asai et al. "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (2023)

工作流程（简化版）：
    1. 判断「要不要检索」（ISREL：query 能否直接回答？）
    2. 如果需要检索 → Dense/Hybrid 召回候选 chunks
    3. 对每个候选 chunk 打「支持度」分（ISSUP：这个 chunk 支持回答 query 吗？）
    4. 过滤低分 chunk，只保留 ISSUP >= 0.7 的 chunk
    5. 如果过滤后为空 → 触发 CRAG 降级（Web 搜索兜底）

本项目的简化实现（不用原论文的 LoRA 微调版本）：
    用 LLM prompt 模拟三个反思步骤（ISRET / ISSUP / ISUSE）
    原论文需要微调 Llama-2，本项目用 GPT-4o-mini few-shot 近似。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.rag.retrievers.base import MetadataFilter, RetrievedChunk

logger = logging.getLogger(__name__)

_ISRET_PROMPT = """\
判断以下问题是否需要检索外部知识才能回答（回答 yes 或 no）：
问题：{query}"""

_ISSUP_PROMPT = """\
以下文档片段能在多大程度上支持回答这个问题？
打分 0.0~1.0（0=完全不相关，1=完全支持回答）。
只返回小数，不要其他文字。

问题：{query}
文档：{content}"""


class SelfRAGPipeline:
    """Self-RAG 流程（简化版，用 LLM prompt 模拟反思步骤）。"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        sup_threshold: float = 0.5,
    ) -> None:
        """
        Args:
            model         : LLM 模型（反思步骤用）
            sup_threshold : ISSUP 阈值，低于此分的 chunk 过滤掉
        """
        self._model = model
        self.sup_threshold = sup_threshold
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def _should_retrieve(self, query: str) -> bool:
        """ISRET：判断是否需要检索（简单 query 直接回答，不走检索）。"""
        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": _ISRET_PROMPT.format(query=query)}],
            temperature=0,
            max_tokens=5,
        )
        answer = resp.choices[0].message.content.strip().lower()
        return "yes" in answer

    async def _score_chunk(self, query: str, content: str) -> float:
        """ISSUP：对单个 chunk 打「支持度」分。"""
        try:
            resp = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": _ISSUP_PROMPT.format(
                            query=query, content=content[:800]
                        ),
                    }
                ],
                temperature=0,
                max_tokens=10,
            )
            score_str = resp.choices[0].message.content.strip()
            return float(score_str)
        except (ValueError, Exception):
            return 0.5  # 解析失败默认中等分

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Self-RAG 检索流程。

        降级链路：
            需要检索 → Hybrid 召回 → ISSUP 过滤 → 过滤后空 → CRAG 降级
        """
        # Step 1：ISRET - 要不要检索？
        needs_retrieval = await self._should_retrieve(query)
        if not needs_retrieval:
            logger.debug("[self_rag] ISRET=no，query 不需要检索")
            return []  # 调用方直接用 LLM 回答（不依赖 context）

        # Step 2：Hybrid 召回候选
        from app.rag.retrievers import HybridRetriever

        candidates = await HybridRetriever(expand_parent=False).retrieve(
            query, top_k=top_k * 2, filters=MetadataFilter()
        )

        if not candidates:
            return []

        # Step 3：ISSUP 并发打分（限制并发数）
        sem = asyncio.Semaphore(5)

        async def _score_with_sem(chunk: RetrievedChunk) -> tuple[RetrievedChunk, float]:
            async with sem:
                score = await self._score_chunk(query, chunk.content)
                return chunk, score

        scored_pairs = await asyncio.gather(
            *(_score_with_sem(c) for c in candidates)
        )

        # Step 4：过滤低分 chunk
        filtered = [
            chunk for chunk, score in scored_pairs
            if score >= self.sup_threshold
        ]

        logger.debug(
            "[self_rag] 召回 %d → ISSUP 过滤后 %d（阈值=%.1f）",
            len(candidates), len(filtered), self.sup_threshold,
        )

        if not filtered:
            # Step 5：降级到 CRAG
            logger.info("[self_rag] ISSUP 全部低分，降级到 CRAG")
            from app.rag.adaptive.crag import CRAGPipeline
            return await CRAGPipeline().retrieve(query, top_k=top_k)

        return filtered[:top_k]
