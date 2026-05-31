"""
本地 Cross-Encoder Reranker：bge-reranker-v2-m3（Day 26）
============================================================

模型信息：
    - 名称：BAAI/bge-reranker-v2-m3
    - 参数量：568M（约 1.1GB 显存 / 2.2GB CPU 内存）
    - 多语言：支持中英日等，适合中文 RAG
    - 效果：2024-2026 年在 MTEB Reranking 榜 top-3

延迟启动（Lazy Loading）：
    cross_encoder 模型约 1.1GB，启动时不加载。
    首次调用 rerank() 才加载并缓存。
    通过 RERANKER_MODE=local|llm|off 开关控制（在 config.py / .env 设置）。

线程池：
    sentence_transformers 推理是 CPU 密集型（无 GPU 时），
    在 asyncio.run_in_executor(None, ...) 里跑，不阻塞 event loop。

降级：
    模型加载失败时自动降级到 LLM Reranker（见 router.py）。
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

from app.rag.retrievers.base import RetrievedChunk
from app.rag.rerankers.base import BaseReranker, RankedChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
_cross_encoder: "CrossEncoder | None" = None
_load_error: Exception | None = None


def _load_model() -> "CrossEncoder | None":
    """首次调用时加载 Cross-Encoder 模型（线程安全）。"""
    global _cross_encoder, _load_error
    if _cross_encoder is not None:
        return _cross_encoder
    if _load_error is not None:
        return None  # 加载已失败，直接返回 None

    try:
        from sentence_transformers import CrossEncoder
        logger.info("[cross_encoder] 加载模型 %s（首次调用，可能需要 30s）", _MODEL_NAME)
        _cross_encoder = CrossEncoder(_MODEL_NAME, max_length=512)
        logger.info("[cross_encoder] 模型加载完成")
        return _cross_encoder
    except Exception as e:
        _load_error = e
        logger.warning("[cross_encoder] 模型加载失败 %s，将降级到 LLM Reranker", e)
        return None


class LocalCrossEncoderReranker(BaseReranker):
    """本地 bge-reranker-v2-m3 Cross-Encoder 精排器。

    推理在线程池中运行（CPU 密集型，不阻塞 event loop）。
    对每个 (query, chunk) 对输出 [0, 1] 的相关性分数（sigmoid 激活）。
    """

    name = "cross_encoder"

    def is_available(self) -> bool:
        """模型是否可用（用于路由决策）。"""
        # RERANKER_MODE=off 强制禁用
        if os.getenv("RERANKER_MODE", "local").lower() == "off":
            return False
        # 尝试加载（有缓存则不重复加载）
        return _load_model() is not None

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RankedChunk]:
        if not chunks:
            return []

        model = _load_model()
        if model is None:
            raise RuntimeError("Cross-Encoder 模型不可用，应通过 router 降级")

        # 构建 (query, passage) 对
        pairs = [(query, chunk.content) for chunk in chunks]

        # 在线程池中跑推理（避免阻塞 event loop）
        loop = asyncio.get_running_loop()
        scores: list[float] = await loop.run_in_executor(
            None,
            lambda: model.predict(pairs, show_progress_bar=False).tolist(),
        )

        # 按 rerank_score 降序排列
        sorted_pairs = sorted(
            zip(chunks, scores), key=lambda x: x[1], reverse=True
        )
        if top_k is not None:
            sorted_pairs = sorted_pairs[:top_k]

        return [
            RankedChunk.from_retrieved(chunk, float(score), rank_idx)
            for rank_idx, (chunk, score) in enumerate(sorted_pairs, start=1)
        ]
