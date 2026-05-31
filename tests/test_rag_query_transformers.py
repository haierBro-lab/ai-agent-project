"""
Day 25 · Query 变换器单元测试
================================

全部 mock LLM 调用（不消耗 API token）。

运行：
    uv run pytest tests/test_rag_query_transformers.py -v
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.rag.query_transformers.base import TransformResult


# ============================================================
# 工具：构造 mock OpenAI 响应
# ============================================================


def _mock_completion(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ============================================================
# Test: QueryRewriteTransformer
# ============================================================


@pytest.mark.asyncio
async def test_rewrite_returns_rewritten_query():
    from app.rag.query_transformers.rewrite import QueryRewriteTransformer

    t = QueryRewriteTransformer()
    mock_resp = _mock_completion("pgvector HNSW 索引配置方法")

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("怎么搞那个向量索引")

    assert isinstance(result, TransformResult)
    assert result.queries == ["pgvector HNSW 索引配置方法"]
    assert result.transform == "rewrite"


@pytest.mark.asyncio
async def test_rewrite_fallback_on_empty_response():
    from app.rag.query_transformers.rewrite import QueryRewriteTransformer

    t = QueryRewriteTransformer()
    mock_resp = _mock_completion("")  # LLM 返回空

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("原始 query")

    assert result.queries == ["原始 query"]  # 回退原始


# ============================================================
# Test: HyDETransformer
# ============================================================


@pytest.mark.asyncio
async def test_hyde_returns_hypothetical_doc():
    from app.rag.query_transformers.hyde import HyDETransformer

    t = HyDETransformer()
    hypo_doc = "HNSW（Hierarchical Navigable Small World）是一种图结构的近似最近邻算法..."
    mock_resp = _mock_completion(hypo_doc)

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("HNSW 原理")

    assert result.queries == [hypo_doc]
    assert result.transform == "hyde"
    assert len(result.queries[0]) > 10  # 不应该很短


# ============================================================
# Test: MultiQueryTransformer
# ============================================================


@pytest.mark.asyncio
async def test_multi_query_parses_json():
    from app.rag.query_transformers.multi_query import MultiQueryTransformer

    t = MultiQueryTransformer(n=3)
    variants_json = json.dumps(["变体1", "变体2", "变体3"])
    mock_resp = _mock_completion(variants_json)

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("原始 query")

    # 包含原始 query + 3 个变体（去重后不超过 4 条）
    assert "原始 query" in result.queries
    assert len(result.queries) >= 2


@pytest.mark.asyncio
async def test_multi_query_fallback_on_bad_json():
    from app.rag.query_transformers.multi_query import MultiQueryTransformer

    t = MultiQueryTransformer(n=3)
    mock_resp = _mock_completion("这不是 JSON")

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("原始 query")

    # 解析失败回退到原始 query
    assert result.queries == ["原始 query"]


# ============================================================
# Test: StepBackTransformer
# ============================================================


@pytest.mark.asyncio
async def test_step_back_returns_two_queries():
    from app.rag.query_transformers.step_back import StepBackTransformer

    t = StepBackTransformer()
    abstract = "向量近似最近邻检索原理"
    mock_resp = _mock_completion(abstract)

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("pgvector ef_search 怎么设置")

    assert len(result.queries) == 2
    assert result.queries[0] == "pgvector ef_search 怎么设置"  # 原始
    assert result.queries[1] == abstract                        # 抽象


# ============================================================
# Test: SelfQueryTransformer
# ============================================================


@pytest.mark.asyncio
async def test_self_query_extracts_filters():
    from app.rag.query_transformers.self_query import SelfQueryTransformer

    t = SelfQueryTransformer()
    parsed_json = json.dumps({
        "semantic_query": "pgvector 向量数据库",
        "filters": {"strategy": "recursive", "level": 0},
    })
    mock_resp = _mock_completion(parsed_json)

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("recursive 策略切的 pgvector 相关内容")

    assert result.queries == ["pgvector 向量数据库"]
    assert result.filter_hints == {"strategy": "recursive", "level": 0}
    assert result.transform == "self_query"


@pytest.mark.asyncio
async def test_self_query_fallback_on_bad_json():
    from app.rag.query_transformers.self_query import SelfQueryTransformer

    t = SelfQueryTransformer()
    mock_resp = _mock_completion("not json at all")

    with patch.object(t, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        result = await t.transform("原始 query")

    assert result.queries == ["原始 query"]
    assert result.filter_hints == {}


# ============================================================
# Test: 注册中心
# ============================================================


def test_list_transformers():
    from app.rag.query_transformers import list_transformers
    names = list_transformers()
    assert set(names) == {"rewrite", "hyde", "multi_query", "step_back", "self_query"}


def test_get_transformer_unknown_raises():
    from app.rag.query_transformers import get_transformer
    with pytest.raises(KeyError, match="未知变换器"):
        get_transformer("nonexistent")
