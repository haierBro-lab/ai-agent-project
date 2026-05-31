"""
Dense 检索器（pgvector + HNSW）（Day 24）
==========================================

工作流程：
    1. 对 query 调 OpenAI embedding API（text-embedding-3-small，1536 维）
    2. 用 pgvector 的 `<=>` 余弦距离算子找最近邻（HNSW 索引加速）
    3. 过滤 metadata 条件（level / strategy / owner_id / document_ids）
    4. 按余弦相似度排序，返回 top_k 条 RetrievedChunk

HNSW 参数说明（面试重点）：
    建索引时：m=16, ef_construction=64（在迁移文件里）
    查询时：  ef_search=100（越大越准但越慢）
    ef_search 通过 SET hnsw.ef_search=100 在会话级设置；
    默认值 40 在 precision-speed 曲线上偏快，100 偏准。
    Day 24 留了 ef_search 参数，可以做对比压测。

为什么用 pgvector 而非 Milvus？
    见 phase2 计划 §5.2：千万级以下 pgvector + HNSW 够用，
    和业务表同数据库、事务和 JOIN 都方便，运维成本低。
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import AsyncSessionLocal
from app.rag.embeddings import embed_query
from app.rag.retrievers.base import (
    BaseRetriever,
    MetadataFilter,
    RetrievedChunk,
    register_retriever,
)

logger = logging.getLogger(__name__)


class DenseRetriever(BaseRetriever):
    """pgvector 余弦距离 Dense 检索器。

    直接写原生 SQL，用 pgvector 的 `<=>` 算子；
    不走 SQLAlchemy ORM，因为向量操作不在 ORM 表达范围内。
    """

    name = "dense"
    label = "向量检索（Dense）"

    def __init__(self, ef_search: int = 100) -> None:
        """
        Args:
            ef_search: HNSW 查询参数，越大召回率越高但延迟越高。
                       100 在 99% 召回率下延迟约 5ms（千万级 chunk）。
        """
        self.ef_search = ef_search

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """向量检索主流程。

        分两步：
            1. embed query → 调 OpenAI API
            2. pgvector 余弦距离查询（原生 SQL + 参数化）
        """
        if filters is None:
            filters = MetadataFilter()

        # Step 1：query embedding
        query_vec = await embed_query(query)
        query_vec_str = f"[{','.join(str(v) for v in query_vec)}]"

        # Step 2：构建过滤条件（JSONB 查询）
        where_clauses: list[str] = ["embedding IS NOT NULL"]
        params: dict[str, Any] = {
            "top_k": top_k,
            "query_vec": query_vec_str,
        }

        if filters.level is not None:
            where_clauses.append("level = :level")
            params["level"] = filters.level

        if filters.strategy is not None:
            # JSONB ->> 取字段值（字符串比较）
            where_clauses.append("metadata->>'strategy' = :strategy")
            params["strategy"] = filters.strategy

        if filters.owner_id is not None:
            # owner_id 存在文档表，这里通过子查询过滤（Day 32 完整实现 ACL）
            where_clauses.append(
                "document_id IN ("
                "  SELECT id FROM rag_documents WHERE owner_id = :owner_id"
                ")"
            )
            params["owner_id"] = filters.owner_id

        if filters.document_ids is not None and len(filters.document_ids) > 0:
            # 参数化 IN 列表：用 ANY(:ids) 传 array
            where_clauses.append("document_id = ANY(:doc_ids)")
            params["doc_ids"] = filters.document_ids

        for k, v in filters.extra.items():
            # 自定义 JSONB 字段精确匹配（简单 string 比较）
            where_clauses.append(f"metadata->>{k!r} = :extra_{k}")
            params[f"extra_{k}"] = str(v)

        where_sql = " AND ".join(where_clauses)

        # 用 <=> 余弦距离（越小越相似），distance ∈ [0, 2]
        # 相似度 = 1 - distance / 2，映射到 [0, 1]
        sql = text(
            f"""
            SET LOCAL hnsw.ef_search = {self.ef_search};
            SELECT
                id,
                document_id,
                content,
                metadata,
                1 - (embedding <=> :query_vec::vector) AS similarity
            FROM rag_chunks
            WHERE {where_sql}
            ORDER BY embedding <=> :query_vec::vector
            LIMIT :top_k
            """
        )

        async with AsyncSessionLocal() as db:
            # SET LOCAL 只在当前事务内生效，不影响其他连接
            rows = (await db.execute(sql, params)).fetchall()

        results: list[RetrievedChunk] = []
        for rank_idx, row in enumerate(rows, start=1):
            chunk_id, doc_id, content, meta, similarity = row
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    content=content,
                    score=float(similarity),
                    meta=meta or {},
                    retriever=self.name,
                    rank=rank_idx,
                )
            )

        logger.debug("[dense] query=%r top_k=%d 召回=%d", query[:30], top_k, len(results))
        return results


# 模块 import 时自动注册（与 Day 23 chunking strategies 同款模式）
register_retriever(DenseRetriever())
