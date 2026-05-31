"""GraphRAG 子模块（Day 27-28）。

GRAPHRAG_ENABLED=true 时才实际连接 Neo4j。
"""
from app.rag.graph.neo4j_client import get_neo4j_driver, close_neo4j_driver, is_graphrag_enabled
from app.rag.graph.entity_extractor import EntityExtractor, Entity
from app.rag.graph.relation_extractor import RelationExtractor, Relation
from app.rag.graph.graph_store import GraphStore
from app.rag.graph.community_detection import CommunityDetector
from app.rag.graph.graph_retriever import GraphRetriever, HybridGraphRetriever

__all__ = [
    "get_neo4j_driver",
    "close_neo4j_driver",
    "is_graphrag_enabled",
    "EntityExtractor",
    "Entity",
    "RelationExtractor",
    "Relation",
    "GraphStore",
    "CommunityDetector",
    "GraphRetriever",
    "HybridGraphRetriever",
]
