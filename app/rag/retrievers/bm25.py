"""
BM25 稀疏检索器（rank_bm25 + jieba 中文分词）（Day 24）
========================================================

工作流程：
    1. 从 DB 加载所有 chunk（经过 MetadataFilter）的 content
    2. 用 jieba 分词（中文）+ 简单空格切词（英文/代码）
    3. 构建 BM25Okapi 索引
    4. 对 query 分词后查询，返回 top_k 个带分数的 RetrievedChunk

设计权衡（面试要点）：
    Q：为什么不把 BM25 索引做成持久化？
    A：BM25 是「词袋模型」，索引等于 token 频率矩阵。文档增删后
       必须重建（不像 HNSW 可以增量插入）。简单做法是「每次检索重建」，
       适合 chunk 数量 < 100k 的场景（重建 < 500ms）。
       生产方案（> 100k）：用 Elasticsearch / PG 的 tsvector 索引，
       或把 BM25 索引持久化在 Redis，ingestion 时增量更新。

    Q：jieba 怎么处理英文 / 代码片段？
    A：jieba 遇到英文会按空格分词，混合文本效果还行。
       进阶方案：NLTK 英文 tokenizer + jieba 中文并发处理。

    Q：BM25 和 Dense 各自的优势？
    A：BM25 精确词命中（关键词搜索好）、无需 embedding 开销；
       Dense 语义理解（近义词 / 改写 / 跨语言好）。
       RRF 融合取两者之长。
"""
from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.rag.models import RagChunk
from app.rag.retrievers.base import (
    BaseRetriever,
    MetadataFilter,
    RetrievedChunk,
    register_retriever,
)

logger = logging.getLogger(__name__)

# 尝试 import jieba；如果未安装（测试环境），用空格分词降级
try:
    import jieba
    jieba.setLogLevel(logging.WARNING)  # 关掉 jieba 初始化 log
    _JIEBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _JIEBA_AVAILABLE = False


def _tokenize(text: str) -> list[str]:
    """分词函数：jieba（中文优先）+ 空格 fallback。

    混合中英文文本：先用 jieba 切，再过滤空 token。
    纯英文 / 代码：jieba 会按空格切，效果与 split() 基本一致。
    """
    if _JIEBA_AVAILABLE:
        tokens = list(jieba.cut(text, cut_all=False))
    else:
        tokens = text.split()
    # 过滤空白、单字符标点
    return [t for t in tokens if len(t.strip()) > 0 and not t.strip() in {",", ".", ":", ";", "，", "。"}]


async def _load_chunks_for_bm25(
    filters: MetadataFilter,
) -> list[tuple[int, int, str, dict[str, Any]]]:
    """从 DB 加载 chunk 内容（用于构建 BM25 索引）。

    Returns:
        list of (chunk_id, document_id, content, meta)
    """
    stmt = select(
        RagChunk.id,
        RagChunk.document_id,
        RagChunk.content,
        RagChunk.meta,
    )

    if filters.level is not None:
        stmt = stmt.where(RagChunk.level == filters.level)

    if filters.document_ids is not None and len(filters.document_ids) > 0:
        stmt = stmt.where(RagChunk.document_id.in_(filters.document_ids))

    # strategy 从 JSONB metadata 过滤
    if filters.strategy is not None:
        from sqlalchemy import cast
        from sqlalchemy.dialects.postgresql import JSONB
        stmt = stmt.where(
            RagChunk.meta["strategy"].astext == filters.strategy
        )

    async with AsyncSessionLocal() as db:
        rows = (await db.execute(stmt)).fetchall()

    return [(r[0], r[1], r[2], r[3] or {}) for r in rows]


class BM25Retriever(BaseRetriever):
    """基于 rank_bm25 的稀疏检索器。

    BM25Okapi 是标准 BM25 的 Okapi 变体，参数 k1=1.5, b=0.75（默认），
    适合大多数文档场景。
    """

    name = "bm25"
    label = "BM25 全文检索"

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """BM25 检索主流程。

        注意：每次调用都会重建索引（适合 chunk 数 < 100k），
        更大规模见模块 docstring 说明的持久化方案。
        """
        if filters is None:
            filters = MetadataFilter()

        # Step 1：加载所有 chunks（受 filters 约束）
        chunks_data = await _load_chunks_for_bm25(filters)
        if not chunks_data:
            logger.debug("[bm25] DB 内无 chunk 可检索")
            return []

        # Step 2：构建 BM25 索引（在线程池里运行 CPU 密集型操作）
        chunk_ids = [r[0] for r in chunks_data]
        doc_ids = [r[1] for r in chunks_data]
        contents = [r[2] for r in chunks_data]
        metas = [r[3] for r in chunks_data]

        tokenized_corpus = [_tokenize(c) for c in contents]

        # rank_bm25 是 CPU 密集型，放到线程池避免阻塞 event loop
        loop = asyncio.get_event_loop()
        bm25_index = await loop.run_in_executor(
            None, BM25Okapi, tokenized_corpus
        )

        # Step 3：query 分词 + 查询
        query_tokens = _tokenize(query)
        if not query_tokens:
            logger.debug("[bm25] query 分词后为空，返回空结果")
            return []

        scores: list[float] = await loop.run_in_executor(
            None, bm25_index.get_scores, query_tokens
        )

        # Step 4：取 top_k，按分数降序
        indexed_scores = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )
        top_indices = [i for i, s in indexed_scores[:top_k] if s > 0]

        results: list[RetrievedChunk] = []
        for rank_idx, idx in enumerate(top_indices, start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_ids[idx],
                    document_id=doc_ids[idx],
                    content=contents[idx],
                    score=float(scores[idx]),
                    meta=metas[idx],
                    retriever=self.name,
                    rank=rank_idx,
                )
            )

        logger.debug(
            "[bm25] query=%r top_k=%d corpus_size=%d 召回=%d",
            query[:30], top_k, len(chunks_data), len(results),
        )
        return results


register_retriever(BM25Retriever())
