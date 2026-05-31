"""
Reranker 路由器（Day 26）
==========================

根据 RERANKER_MODE 环境变量和运行时可用性，自动路由到合适的 Reranker：

    RERANKER_MODE=local （默认）：
        尝试 LocalCrossEncoderReranker，模型不可用则降级到 LLMReranker

    RERANKER_MODE=llm ：
        强制使用 LLMReranker（无需本地 PyTorch）

    RERANKER_MODE=off ：
        不精排，直接把 RetrievedChunk 转为 RankedChunk 原样返回

降级链路：
    LocalCrossEncoder → 加载失败 → LLMReranker → LLM 不可用 → 原样返回（score=0）
"""
from __future__ import annotations

import logging
import os

from app.rag.retrievers.base import RetrievedChunk
from app.rag.rerankers.base import BaseReranker, RankedChunk
from app.rag.rerankers.cross_encoder import LocalCrossEncoderReranker
from app.rag.rerankers.llm_reranker import LLMReranker

logger = logging.getLogger(__name__)


class PassThroughReranker(BaseReranker):
    """No-op Reranker：原样返回（RERANKER_MODE=off 时用）。"""

    name = "passthrough"

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RankedChunk]:
        results = [
            RankedChunk.from_retrieved(c, c.score, rank_idx)
            for rank_idx, c in enumerate(chunks, start=1)
        ]
        return results[:top_k] if top_k is not None else results


# 单例（避免每次 rerank 都实例化 + 尝试加载模型）
_local_reranker = LocalCrossEncoderReranker()
_llm_reranker = LLMReranker()
_passthrough = PassThroughReranker()


def get_reranker() -> BaseReranker:
    """根据 RERANKER_MODE 返回合适的 Reranker 实例。

    路由逻辑：
        off   → PassThroughReranker（不精排）
        llm   → LLMReranker（强制 LLM）
        local → 优先 LocalCrossEncoder，不可用降级 LLM
        other → 默认 local 逻辑
    """
    mode = os.getenv("RERANKER_MODE", "local").lower()

    if mode == "off":
        return _passthrough

    if mode == "llm":
        return _llm_reranker

    # local（默认）：优先本地，降级 LLM
    if _local_reranker.is_available():
        return _local_reranker

    logger.info("[reranker_router] Cross-Encoder 不可用，降级到 LLM Reranker")
    return _llm_reranker


async def rerank_with_fallback(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    top_k: int | None = None,
) -> list[RankedChunk]:
    """带降级保护的精排入口函数。

    失败链路：Cross-Encoder → LLM Reranker → PassThrough
    """
    reranker = get_reranker()

    try:
        return await reranker.rerank(query, chunks, top_k=top_k)
    except Exception as e:
        logger.warning("[reranker] %s 失败 %s，降级到下一级", reranker.name, e)

        # 降级
        if reranker is _local_reranker:
            try:
                return await _llm_reranker.rerank(query, chunks, top_k=top_k)
            except Exception as e2:
                logger.warning("[reranker] LLM Reranker 也失败 %s，降级到 passthrough", e2)

    return await _passthrough.rerank(query, chunks, top_k=top_k)
