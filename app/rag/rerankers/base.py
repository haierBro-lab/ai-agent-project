"""
Reranker 抽象基类（Day 26）
=============================

Reranker（精排）是 RAG pipeline 的「第二阶段」：
    第一阶段（召回）：Dense/BM25/Hybrid 快速从全库找出 top-50~100 候选
    第二阶段（精排）：Reranker 对候选精确打分，取 top-K 喂 LLM

Cross-Encoder vs Bi-Encoder（面试重点）：
    - Bi-Encoder（Dense 检索用）：query 和 doc 各自 embed，cos 相似度
      → 速度快（可预计算 doc 向量），但精度低（两者 embedding 独立，不交互）
    - Cross-Encoder（Reranker 用）：query + doc 拼接后一起过 BERT
      → 精度高（双向注意力，query 和 doc 充分交互），但慢（每对都要推理）
      → 只用于精排少量候选（50~100 条），不用于全库扫描

本项目实现：
    LocalCrossEncoderReranker  : bge-reranker-v2-m3（本地推理，主路）
    LLMReranker                : GPT-4o-mini LLM 打分（降级路）
    RerankerRouter             : 自动路由（按 query 长度 / 可用性）
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from app.rag.retrievers.base import RetrievedChunk


@dataclass
class RankedChunk:
    """精排后的结果（在 RetrievedChunk 上叠加 rerank_score）。"""

    chunk_id: int
    document_id: int
    content: str
    score: float         # 原始召回分数（RRF / cosine）
    rerank_score: float  # Reranker 精排分数（[0, 1]，越高越相关）
    meta: dict[str, Any]
    retriever: str
    rank: int            # 精排后排名

    @classmethod
    def from_retrieved(cls, chunk: RetrievedChunk, rerank_score: float, rank: int) -> "RankedChunk":
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            content=chunk.content,
            score=chunk.score,
            rerank_score=rerank_score,
            meta=chunk.meta,
            retriever=chunk.retriever,
            rank=rank,
        )


class BaseReranker(ABC):
    """所有 Reranker 的抽象基类。"""

    name: str = ""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RankedChunk]:
        """对 chunks 精排，返回按 rerank_score 降序的 RankedChunk 列表。

        Args:
            query  : 原始用户 query
            chunks : 第一阶段召回的候选 chunks
            top_k  : 精排后取 top_k；None 表示返回所有
        """
