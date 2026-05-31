"""
Day 24 · 多路召回检索器单元测试
================================

测试策略：
    - DenseRetriever / BM25Retriever / HybridRetriever 全部 mock DB 操作
      （不依赖真实 PostgreSQL，CI 可以跑）
    - RRF 融合逻辑用纯内存数据验证算法正确性
    - MetadataFilter 过滤逻辑验证
    - expand_to_parent 展开逻辑验证

运行：
    uv run pytest tests/test_rag_retrievers.py -v
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.rag.retrievers.base import MetadataFilter, RetrievedChunk
from app.rag.retrievers.hybrid import rrf_fuse, expand_to_parent


# ============================================================
# 辅助数据
# ============================================================


def make_chunk(chunk_id: int, score: float, retriever: str = "dense", doc_id: int = 1, meta: dict | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        content=f"chunk content {chunk_id}",
        score=score,
        meta=meta or {},
        retriever=retriever,
        rank=0,
    )


# ============================================================
# Test: MetadataFilter 默认值
# ============================================================


def test_metadata_filter_defaults():
    """MetadataFilter 默认 level=0（只取叶子 chunk）。"""
    f = MetadataFilter()
    assert f.level == 0
    assert f.strategy is None
    assert f.owner_id is None
    assert f.document_ids is None
    assert f.extra == {}


def test_metadata_filter_custom():
    f = MetadataFilter(level=1, strategy="recursive", document_ids=[1, 2])
    assert f.level == 1
    assert f.strategy == "recursive"
    assert f.document_ids == [1, 2]


# ============================================================
# Test: RRF 融合算法正确性
# ============================================================


def test_rrf_fuse_single_retriever():
    """单路 retriever，RRF 分数 = 1 / (k + rank)，k=60。"""
    chunks = [make_chunk(i + 1, score=1.0 - i * 0.1) for i in range(3)]
    # 手动填 rank
    for i, c in enumerate(chunks):
        c.rank = i + 1

    result = rrf_fuse([chunks], k=60, top_k=3)
    assert len(result) == 3
    # chunk_id=1 排名最高，score 最大
    assert result[0].chunk_id == 1
    # score 应等于 1/(60+1) ≈ 0.01639
    expected_score = 1.0 / (60 + 1)
    assert abs(result[0].score - expected_score) < 1e-6


def test_rrf_fuse_two_retrievers_overlap():
    """两路 retriever 都返回同一个 chunk，RRF 分数应累加。"""
    # chunk_id=5 同时出现在两路，排名都是第 1
    chunk_dense = make_chunk(5, score=0.9, retriever="dense")
    chunk_dense.rank = 1
    chunk_bm25 = make_chunk(5, score=50.0, retriever="bm25")
    chunk_bm25.rank = 1

    # 其他 chunk 只在 dense 中
    chunk_only_dense = make_chunk(6, score=0.8, retriever="dense")
    chunk_only_dense.rank = 2

    result = rrf_fuse([[chunk_dense, chunk_only_dense], [chunk_bm25]], k=60, top_k=5)

    # chunk_id=5 分数 = 1/(60+1) + 1/(60+1) = 2/61
    top = result[0]
    assert top.chunk_id == 5
    expected = 2.0 / 61
    assert abs(top.score - expected) < 1e-6
    assert top.retriever == "hybrid"


def test_rrf_fuse_top_k_truncation():
    """rrf_fuse 只返回 top_k 条。"""
    chunks = [make_chunk(i + 1, score=float(10 - i)) for i in range(10)]
    for i, c in enumerate(chunks):
        c.rank = i + 1
    result = rrf_fuse([chunks], k=60, top_k=3)
    assert len(result) == 3


def test_rrf_fuse_empty_input():
    """空输入返回空列表。"""
    result = rrf_fuse([], k=60, top_k=10)
    assert result == []


def test_rrf_fuse_all_empty_retrievers():
    result = rrf_fuse([[], []], k=60, top_k=10)
    assert result == []


# ============================================================
# Test: expand_to_parent
# ============================================================


@pytest.mark.asyncio
async def test_expand_to_parent_no_parent_chunks():
    """没有 parent_chunk_index 的 chunk 不被展开，原样返回。"""
    chunks = [
        make_chunk(1, score=0.9, meta={}),
        make_chunk(2, score=0.8, meta={}),
    ]
    result = await expand_to_parent(chunks)
    assert len(result) == 2
    assert result[0].content == "chunk content 1"


@pytest.mark.asyncio
async def test_expand_to_parent_replaces_content():
    """有 parent_chunk_index 的 child chunk 被展开为 parent 内容。"""
    child_chunk = make_chunk(
        10,
        score=0.9,
        doc_id=1,
        meta={"parent_chunk_index": 0},
    )

    # Mock DB 返回 parent content
    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = "这是 parent chunk 的完整内容"
    mock_session.execute = AsyncMock(return_value=mock_result)

    result = await expand_to_parent([child_chunk], db_session=mock_session)

    assert len(result) == 1
    assert result[0].content == "这是 parent chunk 的完整内容"
    assert result[0].meta.get("expanded_to_parent") is True


@pytest.mark.asyncio
async def test_expand_to_parent_dedup_same_parent():
    """两个 child 指向同一 parent，去重后只返回一条（保留分数较高的）。"""
    child_high = make_chunk(10, score=0.9, doc_id=1, meta={"parent_chunk_index": 0})
    child_low = make_chunk(11, score=0.5, doc_id=1, meta={"parent_chunk_index": 0})

    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = "parent content"
    mock_session.execute = AsyncMock(return_value=mock_result)

    result = await expand_to_parent([child_high, child_low], db_session=mock_session)

    # 两条 child → 一条 parent（因为同一 (doc_id, parent_chunk_index)）
    assert len(result) == 1
    assert result[0].score == 0.9  # 保留高分的


# ============================================================
# Test: BM25 分词（tokenizer 单元测试，不依赖 DB）
# ============================================================


def test_bm25_tokenize_chinese():
    """jieba 中文分词基本功能。"""
    from app.rag.retrievers.bm25 import _tokenize

    tokens = _tokenize("我爱北京天安门")
    # jieba 切词后应包含「北京」「天安门」
    assert len(tokens) > 1
    joined = "".join(tokens)
    assert "北京" in joined or "天安门" in joined


def test_bm25_tokenize_english():
    from app.rag.retrievers.bm25 import _tokenize

    tokens = _tokenize("hello world python")
    assert "hello" in tokens
    assert "python" in tokens


def test_bm25_tokenize_empty():
    from app.rag.retrievers.bm25 import _tokenize

    tokens = _tokenize("")
    assert tokens == []


# ============================================================
# Test: DenseRetriever（mock embed + DB）
# ============================================================


@pytest.mark.asyncio
async def test_dense_retriever_returns_results():
    """DenseRetriever 正常流程（mock embed_query + DB）。"""
    from app.rag.retrievers.dense import DenseRetriever

    retriever = DenseRetriever(ef_search=40)

    fake_vec = [0.1] * 1536
    fake_rows = [
        (1, 1, "chunk A content", {"strategy": "recursive"}, 0.92),
        (2, 1, "chunk B content", {"strategy": "recursive"}, 0.85),
    ]

    with patch("app.rag.retrievers.dense.embed_query", new_callable=AsyncMock) as mock_embed, \
         patch("app.rag.retrievers.dense.AsyncSessionLocal") as mock_session_cls:

        mock_embed.return_value = fake_vec

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.fetchall.return_value = fake_rows
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = mock_session

        results = await retriever.retrieve("test query", top_k=5)

    assert len(results) == 2
    assert results[0].chunk_id == 1
    assert results[0].score == 0.92
    assert results[0].retriever == "dense"
    assert results[0].rank == 1


# ============================================================
# Test: HybridRetriever 编排
# ============================================================


@pytest.mark.asyncio
async def test_hybrid_retriever_fuses_two_routes():
    """HybridRetriever 并发跑两路 retriever，RRF 融合结果。"""
    from app.rag.retrievers.hybrid import HybridRetriever

    # Mock 两个 retriever
    mock_dense = AsyncMock(spec=["retrieve", "name"])
    mock_dense.name = "dense"
    dense_results = [make_chunk(1, 0.9), make_chunk(2, 0.8)]
    for i, c in enumerate(dense_results):
        c.rank = i + 1
    mock_dense.retrieve = AsyncMock(return_value=dense_results)

    mock_bm25 = AsyncMock(spec=["retrieve", "name"])
    mock_bm25.name = "bm25"
    bm25_results = [make_chunk(2, 30.0), make_chunk(3, 20.0)]
    for i, c in enumerate(bm25_results):
        c.rank = i + 1
    mock_bm25.retrieve = AsyncMock(return_value=bm25_results)

    hybrid = HybridRetriever(
        retrievers=[mock_dense, mock_bm25],
        expand_parent=False,  # 不展开 parent，避免 DB 调用
    )

    results = await hybrid.retrieve("test query", top_k=3)

    # chunk_id=2 同时被两路召回，应排最前
    assert results[0].chunk_id == 2
    assert results[0].retriever == "hybrid"
    assert len(results) <= 3


@pytest.mark.asyncio
async def test_hybrid_retriever_one_route_fails():
    """一路 retriever 失败，另一路正常返回（不抛异常）。"""
    from app.rag.retrievers.hybrid import HybridRetriever

    mock_dense = AsyncMock(spec=["retrieve", "name"])
    mock_dense.name = "dense"
    mock_dense.retrieve = AsyncMock(side_effect=RuntimeError("DB 连接失败"))

    mock_bm25 = AsyncMock(spec=["retrieve", "name"])
    mock_bm25.name = "bm25"
    bm25_results = [make_chunk(1, 10.0)]
    bm25_results[0].rank = 1
    mock_bm25.retrieve = AsyncMock(return_value=bm25_results)

    hybrid = HybridRetriever(
        retrievers=[mock_dense, mock_bm25],
        expand_parent=False,
    )

    # 即使 dense 失败，也不应抛异常
    results = await hybrid.retrieve("test query", top_k=5)
    assert len(results) == 1
    assert results[0].chunk_id == 1
