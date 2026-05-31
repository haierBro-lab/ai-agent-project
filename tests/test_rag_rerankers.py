"""
Day 26 · Reranker 单元测试
============================

策略：
    - Cross-Encoder：mock sentence_transformers.CrossEncoder，不下载模型
    - LLM Reranker：mock OpenAI client
    - Router：验证降级链路

运行：uv run pytest tests/test_rag_rerankers.py -v
"""
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.rag.retrievers.base import RetrievedChunk
from app.rag.rerankers.base import RankedChunk


def make_retrieved(chunk_id: int, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        content=f"chunk content {chunk_id}",
        score=score,
        meta={},
        retriever="dense",
        rank=chunk_id,
    )


# ============================================================
# Test: PassThroughReranker
# ============================================================


@pytest.mark.asyncio
async def test_passthrough_reranker_preserves_order():
    from app.rag.rerankers.router import PassThroughReranker

    reranker = PassThroughReranker()
    chunks = [make_retrieved(i + 1, score=float(5 - i)) for i in range(5)]
    results = await reranker.rerank("query", chunks, top_k=3)

    assert len(results) == 3
    assert all(isinstance(r, RankedChunk) for r in results)
    # score 来自原始 RetrievedChunk.score
    assert results[0].rerank_score == chunks[0].score


# ============================================================
# Test: LocalCrossEncoderReranker（mock 模型）
# ============================================================


@pytest.mark.asyncio
async def test_cross_encoder_reranks_correctly():
    from app.rag.rerankers.cross_encoder import LocalCrossEncoderReranker
    import app.rag.rerankers.cross_encoder as ce_module

    chunks = [make_retrieved(1), make_retrieved(2), make_retrieved(3)]
    # Mock predict 返回：chunk 2 最相关
    mock_model = MagicMock()
    import numpy as np
    mock_model.predict.return_value = np.array([0.2, 0.9, 0.5])

    # 直接替换模块级缓存
    original = ce_module._cross_encoder
    ce_module._cross_encoder = mock_model
    ce_module._load_error = None

    try:
        reranker = LocalCrossEncoderReranker()
        results = await reranker.rerank("test query", chunks, top_k=2)
    finally:
        ce_module._cross_encoder = original

    assert len(results) == 2
    assert results[0].chunk_id == 2   # 最高分
    assert abs(results[0].rerank_score - 0.9) < 0.01
    assert results[0].rank == 1


@pytest.mark.asyncio
async def test_cross_encoder_unavailable():
    from app.rag.rerankers.cross_encoder import LocalCrossEncoderReranker
    import app.rag.rerankers.cross_encoder as ce_module

    ce_module._cross_encoder = None
    ce_module._load_error = RuntimeError("模型文件不存在")

    reranker = LocalCrossEncoderReranker()
    assert not reranker.is_available()

    with pytest.raises(RuntimeError, match="Cross-Encoder"):
        await reranker.rerank("query", [make_retrieved(1)])

    # 清理状态
    ce_module._load_error = None


# ============================================================
# Test: LLMReranker
# ============================================================


@pytest.mark.asyncio
async def test_llm_reranker_parses_scores():
    from app.rag.rerankers.llm_reranker import LLMReranker
    import json

    reranker = LLMReranker()
    chunks = [make_retrieved(1), make_retrieved(2), make_retrieved(3)]

    score_list = [{"id": 0, "score": 3}, {"id": 1, "score": 9}, {"id": 2, "score": 6}]
    mock_content = json.dumps(score_list)

    msg = MagicMock()
    msg.content = mock_content
    choice = MagicMock()
    choice.message = msg
    mock_resp = MagicMock()
    mock_resp.choices = [choice]

    with patch.object(reranker, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        results = await reranker.rerank("test query", chunks, top_k=3)

    assert results[0].chunk_id == 2   # score=9 最高
    assert abs(results[0].rerank_score - 0.9) < 0.01
    assert results[1].chunk_id == 3   # score=6


@pytest.mark.asyncio
async def test_llm_reranker_handles_bad_json():
    from app.rag.rerankers.llm_reranker import LLMReranker

    reranker = LLMReranker()
    chunks = [make_retrieved(1)]

    msg = MagicMock()
    msg.content = "not json"
    choice = MagicMock()
    choice.message = msg
    mock_resp = MagicMock()
    mock_resp.choices = [choice]

    with patch.object(reranker, "_get_client") as mock_get_client:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        mock_get_client.return_value = mock_client

        results = await reranker.rerank("query", chunks)

    # 解析失败回退 score=0
    assert len(results) == 1
    assert results[0].rerank_score == 0.0


# ============================================================
# Test: Router 降级链路
# ============================================================


def test_get_reranker_off_mode():
    from app.rag.rerankers.router import get_reranker, PassThroughReranker

    with patch.dict(os.environ, {"RERANKER_MODE": "off"}):
        reranker = get_reranker()
    assert isinstance(reranker, PassThroughReranker)


def test_get_reranker_llm_mode():
    from app.rag.rerankers.router import get_reranker
    from app.rag.rerankers.llm_reranker import LLMReranker

    with patch.dict(os.environ, {"RERANKER_MODE": "llm"}):
        reranker = get_reranker()
    assert isinstance(reranker, LLMReranker)
