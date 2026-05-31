"""
GraphRAG 图存储（Day 27）
==========================

把 Entity / Relation 写入 Neo4j，并与 pgvector chunk 建立链接。

图模型：
    (:Entity {id, name, type})         - 实体节点
    (:DocChunk {chunk_id, doc_id})     - 文档 chunk 节点（链接向量检索）
    (:Community {community_id, level}) - Community Detection 节点（Day 28）

    (:Entity)-[:MENTIONED_IN]->(:DocChunk)    - 实体出现在 chunk 中
    (:Entity)-[:RELATION_TYPE]->(:Entity)     - 实体间关系（动态边类型）
    (:Entity)-[:BELONGS_TO]->(:Community)     - 实体归属社区（Day 28）

Cypher 使用 MERGE（幂等）：
    相同实体/关系存在时不重复创建，只更新属性。
    支持流水线重跑（idempotent ingestion）。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.rag.graph.entity_extractor import Entity
from app.rag.graph.relation_extractor import Relation

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class GraphStore:
    """封装 Neo4j 的 GraphRAG 写操作。"""

    async def upsert_entities(self, entities: list[Entity]) -> None:
        """MERGE 写入实体节点（幂等）。"""
        if not entities:
            return
        from app.rag.graph.neo4j_client import run_query

        for entity in entities:
            await run_query(
                """
                MERGE (e:Entity {id: $id})
                SET e.name = $name,
                    e.type = $type
                """,
                {"id": entity.id, "name": entity.name, "type": entity.type},
            )
            # 建立 Entity → DocChunk 链接
            for chunk_id in entity.chunk_ids:
                await run_query(
                    """
                    MERGE (c:DocChunk {chunk_id: $chunk_id})
                    MERGE (e:Entity {id: $entity_id})
                    MERGE (e)-[:MENTIONED_IN]->(c)
                    """,
                    {"chunk_id": chunk_id, "entity_id": entity.id},
                )
        logger.debug("[graph_store] upsert %d entities", len(entities))

    async def upsert_relations(self, relations: list[Relation]) -> None:
        """MERGE 写入关系边（幂等，关系类型作为动态边标签）。"""
        if not relations:
            return
        from app.rag.graph.neo4j_client import run_query

        for rel in relations:
            # Cypher 不支持参数化边类型，用 APOC 或字符串插值
            # 这里用 APOC apoc.merge.relationship（如未安装则用 CALL）
            # 降级方案：将关系类型存为 type 属性的 :RELATED 边
            cypher = f"""
            MERGE (h:Entity {{id: $head}})
            MERGE (t:Entity {{id: $tail}})
            MERGE (h)-[r:{rel.relation}]->(t)
            SET r.chunk_id = $chunk_id
            """
            await run_query(
                cypher,
                {"head": rel.head, "tail": rel.tail, "chunk_id": rel.chunk_id},
            )
        logger.debug("[graph_store] upsert %d relations", len(relations))

    async def ingest_chunk(
        self,
        chunk_id: int,
        doc_id: int,
        content: str,
        *,
        use_llm: bool = True,
    ) -> None:
        """从单个 chunk 抽取实体/关系并写入图。

        全流程：entity_extractor → relation_extractor → upsert
        """
        from app.rag.graph.entity_extractor import EntityExtractor
        from app.rag.graph.relation_extractor import RelationExtractor
        from app.rag.graph.neo4j_client import run_query

        # 确保 DocChunk 节点存在
        await run_query(
            "MERGE (c:DocChunk {chunk_id: $chunk_id}) SET c.doc_id = $doc_id",
            {"chunk_id": chunk_id, "doc_id": doc_id},
        )

        extractor = EntityExtractor(use_llm=use_llm)
        entities = await extractor.extract(content, chunk_id=chunk_id)
        await self.upsert_entities(entities)

        rel_extractor = RelationExtractor()
        entity_names = [e.name for e in entities]
        relations = await rel_extractor.extract(
            content, entities=entity_names, chunk_id=chunk_id
        )
        await self.upsert_relations(relations)

        logger.info(
            "[graph_store] chunk %d: %d entities, %d relations",
            chunk_id, len(entities), len(relations),
        )

    async def get_entity_subgraph(
        self,
        entity_ids: list[str],
        *,
        max_hops: int = 2,
        limit: int = 50,
    ) -> dict:
        """取给定实体的子图（N 跳邻居）。

        Returns:
            {"nodes": [...], "edges": [...]}，便于前端可视化
        """
        from app.rag.graph.neo4j_client import run_query

        results = await run_query(
            f"""
            MATCH path = (e:Entity)-[*1..{max_hops}]-(neighbor)
            WHERE e.id IN $entity_ids
            RETURN path
            LIMIT $limit
            """,
            {"entity_ids": entity_ids, "limit": limit},
        )

        nodes: dict[str, dict] = {}
        edges: list[dict] = []

        for record in results:
            path = record.get("path")
            if path is None:
                continue
            for node in path.nodes:
                nid = node.get("id") or str(node.id)
                nodes[nid] = {
                    "id": nid,
                    "labels": list(node.labels),
                    "properties": dict(node),
                }
            for rel in path.relationships:
                edges.append({
                    "start": rel.start_node.get("id"),
                    "end": rel.end_node.get("id"),
                    "type": rel.type,
                })

        return {"nodes": list(nodes.values()), "edges": edges}
