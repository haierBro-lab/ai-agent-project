"""
GraphRAG 检索器（Day 28）
==========================

两种检索模式：
    1. GraphRetriever：纯图检索
       - 从 query 抽取实体 → 在 Neo4j 找匹配实体 → 子图遍历（N 跳邻居）
       - 把子图节点关联的 chunk_ids 取出 → 从 pgvector 取 chunk 内容

    2. HybridGraphRetriever：图 + 向量混合
       - 先向量检索（Dense/Hybrid）取 top-K 候选
       - 提取候选中出现的实体 → 扩展子图 → 合并更多 chunk

图检索的独特价值：
    - 多跳推理：「A 使用 B，B 依赖 C，C 有什么问题？」
    - 关系型问题：「pgvector 和 Milvus 有什么相同点？」（通过共享上级实体连接）
    - 全局摘要：Community Summary 可以回答「整批文档讲了什么」
"""
from __future__ import annotations

import logging
from typing import Any

from app.rag.retrievers.base import MetadataFilter, RetrievedChunk

logger = logging.getLogger(__name__)


class GraphRetriever:
    """纯图检索器：query → 实体匹配 → 子图 → chunk。"""

    def __init__(self, max_hops: int = 2, max_entities: int = 5) -> None:
        self.max_hops = max_hops
        self.max_entities = max_entities

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """GraphRAG 检索流程。"""
        from app.rag.graph.neo4j_client import run_query, is_graphrag_enabled
        from app.rag.graph.entity_extractor import EntityExtractor
        from app.database import AsyncSessionLocal
        from app.rag.models import RagChunk
        from sqlalchemy import select

        if not is_graphrag_enabled():
            logger.debug("[graph_retriever] GRAPHRAG_ENABLED=false，返回空")
            return []

        # Step 1：从 query 抽取实体（仅 spaCy，不用 LLM 降低延迟）
        extractor = EntityExtractor(use_llm=False)
        entities = await extractor.extract(query)
        entity_ids = [e.id for e in entities[: self.max_entities]]

        if not entity_ids:
            logger.debug("[graph_retriever] query 中未找到实体，回退到 Community 摘要")
            return await self._community_fallback(top_k)

        # Step 2：子图遍历取关联的 chunk_ids
        rows = await run_query(
            f"""
            MATCH (e:Entity)-[*0..{self.max_hops}]-(:Entity)-[:MENTIONED_IN]->(c:DocChunk)
            WHERE e.id IN $entity_ids
            RETURN DISTINCT c.chunk_id AS chunk_id
            LIMIT $limit
            """,
            {"entity_ids": entity_ids, "limit": top_k * 3},
        )
        chunk_ids = [r["chunk_id"] for r in rows if r.get("chunk_id")]

        if not chunk_ids:
            return []

        # Step 3：从 pgvector 取 chunk 内容
        async with AsyncSessionLocal() as db:
            stmt = select(
                RagChunk.id,
                RagChunk.document_id,
                RagChunk.content,
                RagChunk.meta,
            ).where(RagChunk.id.in_(chunk_ids[:top_k]))
            rows_pg = (await db.execute(stmt)).fetchall()

        results: list[RetrievedChunk] = []
        for rank_idx, row in enumerate(rows_pg, start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=row[0],
                    document_id=row[1],
                    content=row[2],
                    score=1.0 / rank_idx,  # 简单逆序分数
                    meta=row[3] or {},
                    retriever="graph",
                    rank=rank_idx,
                )
            )

        logger.debug("[graph_retriever] entity_ids=%s → %d chunks", entity_ids, len(results))
        return results

    async def _community_fallback(self, top_k: int) -> list[RetrievedChunk]:
        """没有匹配实体时，返回 Community Summary 作为上下文。"""
        from app.rag.graph.neo4j_client import run_query

        rows = await run_query(
            "MATCH (c:Community) WHERE c.summary IS NOT NULL "
            "RETURN c.community_id AS id, c.summary AS summary "
            f"LIMIT {top_k}"
        )

        return [
            RetrievedChunk(
                chunk_id=-i,        # 负数表示虚拟 chunk（社区摘要）
                document_id=-1,
                content=r.get("summary", ""),
                score=0.5,
                meta={"source": "community_summary", "community_id": r.get("id")},
                retriever="graph_community",
                rank=i,
            )
            for i, r in enumerate(rows, start=1)
        ]


class HybridGraphRetriever:
    """图 + 向量混合检索器（Day 28）。

    Step 1: 向量召回（Dense/Hybrid）
    Step 2: 提取召回 chunk 中出现的实体
    Step 3: 子图扩展（找相关实体的额外 chunk）
    Step 4: RRF 融合向量结果和图扩展结果
    """

    def __init__(
        self,
        vector_top_k: int = 10,
        graph_expand_hops: int = 1,
    ) -> None:
        self.vector_top_k = vector_top_k
        self.graph_expand_hops = graph_expand_hops

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid Graph Retrieval。"""
        from app.rag.retrievers import HybridRetriever
        from app.rag.retrievers.hybrid import rrf_fuse
        from app.rag.graph.neo4j_client import is_graphrag_enabled

        # Step 1：向量检索
        vector_retriever = HybridRetriever(expand_parent=False)
        vector_results = await vector_retriever.retrieve(
            query, top_k=self.vector_top_k, filters=filters
        )

        # Step 2-3：图扩展（仅当 GraphRAG 启用）
        if is_graphrag_enabled() and vector_results:
            graph_retriever = GraphRetriever(max_hops=self.graph_expand_hops)
            graph_results = await graph_retriever.retrieve(query, top_k=top_k)
        else:
            graph_results = []

        if not graph_results:
            return vector_results[:top_k]

        # Step 4：RRF 融合
        fused = rrf_fuse([vector_results, graph_results], k=60, top_k=top_k)
        return fused
