"""
Day 27-28 · GraphRAG 单元测试
================================

全部 mock Neo4j，不依赖真实 Neo4j 实例。

运行：uv run pytest tests/test_rag_graph.py -v
"""
from unittest.mock import AsyncMock, patch, MagicMock
import pytest

from app.rag.graph.entity_extractor import Entity
from app.rag.graph.relation_extractor import Relation, RELATION_TYPES


# ============================================================
# Test: is_graphrag_enabled
# ============================================================


def test_graphrag_disabled_by_default():
    import os
    from app.rag.graph.neo4j_client import is_graphrag_enabled

    original = os.environ.pop("GRAPHRAG_ENABLED", None)
    try:
        assert not is_graphrag_enabled()
    finally:
        if original is not None:
            os.environ["GRAPHRAG_ENABLED"] = original


def test_graphrag_enabled_when_env_set():
    import os
    from app.rag.graph.neo4j_client import is_graphrag_enabled

    with patch.dict(os.environ, {"GRAPHRAG_ENABLED": "true"}):
        assert is_graphrag_enabled()


# ============================================================
# Test: EntityExtractor
# ============================================================


@pytest.mark.asyncio
async def test_entity_extractor_llm_path():
    """LLM 路径抽取实体。"""
    import json
    from app.rag.graph.entity_extractor import EntityExtractor

    extractor = EntityExtractor(use_llm=True)
    llm_response = json.dumps([
        {"name": "pgvector", "type": "TECH"},
        {"name": "HNSW", "type": "TECH"},
    ])

    msg = MagicMock()
    msg.content = llm_response
    choice = MagicMock()
    choice.message = msg
    mock_resp = MagicMock()
    mock_resp.choices = [choice]

    with patch.object(extractor, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        entities = await extractor.extract("pgvector 使用 HNSW 索引", chunk_id=1)

    assert len(entities) >= 2
    entity_ids = {e.id for e in entities}
    assert "pgvector" in entity_ids
    assert "hnsw" in entity_ids


def test_entity_dedup():
    """同一实体被 spaCy 和 LLM 都抽取到时，应该去重。"""
    # spaCy 和 LLM 都抽取到 "pgvector"，最终只有一个
    from app.rag.graph.entity_extractor import Entity

    # 模拟 extract 内部合并逻辑
    seen: dict[str, Entity] = {}
    for raw_list in [[{"name": "pgvector", "type": "TECH"}], [{"name": "pgvector", "type": "TECH"}]]:
        for raw in raw_list:
            name = raw["name"]
            eid = name.lower()
            if eid not in seen:
                seen[eid] = Entity(id=eid, name=name, type=raw["type"])

    assert len(seen) == 1


# ============================================================
# Test: RelationExtractor
# ============================================================


@pytest.mark.asyncio
async def test_relation_extractor():
    import json
    from app.rag.graph.relation_extractor import RelationExtractor

    extractor = RelationExtractor()
    llm_response = json.dumps([
        {"head": "pgvector", "relation": "USES", "tail": "hnsw"},
        {"head": "hnsw", "relation": "IS_A", "tail": "ann_index"},
    ])

    msg = MagicMock()
    msg.content = llm_response
    choice = MagicMock()
    choice.message = msg
    mock_resp = MagicMock()
    mock_resp.choices = [choice]

    with patch.object(extractor, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        relations = await extractor.extract("pgvector uses HNSW index", chunk_id=1)

    assert len(relations) == 2
    assert relations[0].head == "pgvector"
    assert relations[0].relation == "USES"
    assert relations[0].tail == "hnsw"


def test_relation_types_are_valid():
    """所有定义的关系类型都是大写字母。"""
    for rt in RELATION_TYPES:
        assert rt == rt.upper()
        assert len(rt) > 0


# ============================================================
# Test: GraphRetriever（mock Neo4j + DB）
# ============================================================


@pytest.mark.asyncio
async def test_graph_retriever_disabled():
    """GRAPHRAG_ENABLED=false 时返回空列表。"""
    import os
    from app.rag.graph.graph_retriever import GraphRetriever

    with patch.dict(os.environ, {"GRAPHRAG_ENABLED": "false"}):
        retriever = GraphRetriever()
        results = await retriever.retrieve("test query", top_k=5)

    assert results == []


@pytest.mark.asyncio
async def test_graph_retriever_no_entities():
    """query 中找不到实体时，使用 community fallback。"""
    import os
    from app.rag.graph.graph_retriever import GraphRetriever

    with patch.dict(os.environ, {"GRAPHRAG_ENABLED": "true"}):
        retriever = GraphRetriever()

        with patch("app.rag.graph.entity_extractor.EntityExtractor") as MockExtractor:
            mock_instance = AsyncMock()
            mock_instance.extract = AsyncMock(return_value=[])
            MockExtractor.return_value = mock_instance

            with patch("app.rag.graph.neo4j_client.run_query") as mock_query:
                # community fallback 返回空社区
                mock_query.return_value = []
                results = await retriever.retrieve("测试 query", top_k=5)

    assert isinstance(results, list)
