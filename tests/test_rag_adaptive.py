"""
Day 29：自适应 RAG 测试
========================

覆盖：AdaptiveRouter / SelfRAGPipeline / CRAGPipeline / AgenticRAGPipeline
所有 LLM 调用和外部依赖全部 mock。
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.rag.retrievers.base import RetrievedChunk, MetadataFilter


# ─── 辅助工厂 ────────────────────────────────────────────────────────────────

def _chunk(chunk_id: int, content: str, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        content=content,
        score=score,
        meta={},
        retriever="dense",
        rank=chunk_id,
    )


def _mock_llm_response(content: str):
    """构造 AsyncOpenAI chat.completions.create 的 mock 返回值。"""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ─── AdaptiveRouter ───────────────────────────────────────────────────────────

class TestAdaptiveRouter:
    """测试 QueryComplexity 分类和路由逻辑。"""

    def test_classify_simple_query_by_regex(self):
        """短且无关键词的 query 应被归为 simple。"""
        from app.rag.adaptive.router import AdaptiveRouter, QueryComplexity
        router = AdaptiveRouter()
        result = router.classify_query("什么是 RAG？")
        assert result == QueryComplexity.simple

    def test_classify_complex_query_by_regex(self):
        """含比较/分析/多步骤的 query 应被归为 complex。"""
        from app.rag.adaptive.router import AdaptiveRouter, QueryComplexity
        router = AdaptiveRouter()
        result = router.classify_query("请比较 BM25 和向量检索的区别，分析各自的优缺点")
        assert result == QueryComplexity.complex

    def test_classify_global_summary_query(self):
        """含「所有/整体/全部」的 query 应被归为 global_summary。"""
        from app.rag.adaptive.router import AdaptiveRouter, QueryComplexity
        router = AdaptiveRouter()
        result = router.classify_query("总结所有文档的主要内容")
        assert result == QueryComplexity.global_summary

    @pytest.mark.asyncio
    async def test_route_simple_uses_dense(self):
        """simple query 路由到 DenseRetriever。"""
        from app.rag.adaptive.router import AdaptiveRouter, QueryComplexity

        mock_chunks = [_chunk(1, "dense result")]
        router = AdaptiveRouter()

        with patch.object(router, "classify_query", return_value=QueryComplexity.simple):
            with patch("app.rag.retrievers.dense.DenseRetriever") as MockDense:
                instance = AsyncMock()
                instance.retrieve = AsyncMock(return_value=mock_chunks)
                MockDense.return_value = instance

                result = await router.route("简单问题", top_k=5)
                assert result == mock_chunks

    @pytest.mark.asyncio
    async def test_route_complex_uses_hybrid(self):
        """complex query 路由到 HybridRetriever。"""
        from app.rag.adaptive.router import AdaptiveRouter, QueryComplexity

        mock_chunks = [_chunk(1, "hybrid result")]
        router = AdaptiveRouter()

        with patch.object(router, "classify_query", return_value=QueryComplexity.complex):
            with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
                instance = AsyncMock()
                instance.retrieve = AsyncMock(return_value=mock_chunks)
                MockHybrid.return_value = instance

                result = await router.route("复杂分析问题", top_k=5)
                assert result == mock_chunks


# ─── SelfRAGPipeline ──────────────────────────────────────────────────────────

class TestSelfRAGPipeline:
    """测试 ISRET + ISSUP 逻辑。"""

    @pytest.mark.asyncio
    async def test_no_retrieval_when_isret_no(self):
        """ISRET=no 时直接返回空列表（不触发检索）。"""
        from app.rag.adaptive.self_rag import SelfRAGPipeline

        pipeline = SelfRAGPipeline()

        with patch.object(
            pipeline, "_should_retrieve", new=AsyncMock(return_value=False)
        ):
            result = await pipeline.retrieve("今天几号？")
            assert result == []

    @pytest.mark.asyncio
    async def test_issup_filters_low_score_chunks(self):
        """ISSUP 低分 chunk 应被过滤掉。"""
        from app.rag.adaptive.self_rag import SelfRAGPipeline

        pipeline = SelfRAGPipeline(sup_threshold=0.5)
        chunks = [_chunk(i, f"content {i}") for i in range(4)]

        scores = [0.8, 0.3, 0.9, 0.2]  # 0 和 2 过阈值

        async def _fake_score(query, content):
            idx = int(content.split()[-1])
            return scores[idx]

        with patch.object(pipeline, "_should_retrieve", new=AsyncMock(return_value=True)):
            with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
                instance = AsyncMock()
                instance.retrieve = AsyncMock(return_value=chunks)
                MockHybrid.return_value = instance

                with patch.object(pipeline, "_score_chunk", side_effect=_fake_score):
                    result = await pipeline.retrieve("test query", top_k=10)

        assert len(result) == 2
        assert all(c.chunk_id in {0, 2} for c in result)

    @pytest.mark.asyncio
    async def test_falls_back_to_crag_when_all_filtered(self):
        """ISSUP 全部低分时，降级到 CRAG。"""
        from app.rag.adaptive.self_rag import SelfRAGPipeline

        pipeline = SelfRAGPipeline(sup_threshold=0.9)
        chunks = [_chunk(1, "some content")]
        crag_chunks = [_chunk(99, "crag result")]

        with patch.object(pipeline, "_should_retrieve", new=AsyncMock(return_value=True)):
            with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
                instance = AsyncMock()
                instance.retrieve = AsyncMock(return_value=chunks)
                MockHybrid.return_value = instance

                with patch.object(pipeline, "_score_chunk", new=AsyncMock(return_value=0.1)):
                    with patch("app.rag.adaptive.crag.CRAGPipeline") as MockCRAG:
                        crag_instance = AsyncMock()
                        crag_instance.retrieve = AsyncMock(return_value=crag_chunks)
                        MockCRAG.return_value = crag_instance

                        result = await pipeline.retrieve("test query", top_k=5)

        assert result == crag_chunks

    @pytest.mark.asyncio
    async def test_score_chunk_fallback_on_parse_error(self):
        """_score_chunk 返回非数字时，fallback 0.5。"""
        from app.rag.adaptive.self_rag import SelfRAGPipeline

        pipeline = SelfRAGPipeline()

        mock_client = MagicMock()
        mock_client.chat = MagicMock()
        mock_client.chat.completions = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_llm_response("not_a_number")
        )

        with patch.object(pipeline, "_get_client", return_value=mock_client):
            score = await pipeline._score_chunk("query", "content")

        assert score == 0.5


# ─── CRAGPipeline ─────────────────────────────────────────────────────────────

class TestCRAGPipeline:
    """测试置信度评估和 web 搜索降级。"""

    @pytest.mark.asyncio
    async def test_high_confidence_returns_internal_only(self):
        """high 置信度只返回内部检索结果。"""
        from app.rag.adaptive.crag import CRAGPipeline

        pipeline = CRAGPipeline()
        internal = [_chunk(i, f"doc {i}") for i in range(5)]

        with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
            instance = AsyncMock()
            instance.retrieve = AsyncMock(return_value=internal)
            MockHybrid.return_value = instance

            with patch.object(
                pipeline, "_evaluate_confidence", new=AsyncMock(return_value="high")
            ):
                result = await pipeline.retrieve("test", top_k=10)

        assert result == internal

    @pytest.mark.asyncio
    async def test_low_confidence_uses_web_search(self):
        """low 置信度触发 web 搜索。"""
        from app.rag.adaptive.crag import CRAGPipeline

        pipeline = CRAGPipeline()
        internal = [_chunk(1, "internal")]
        web_chunks = [_chunk(-1, "web result", score=0.7)]

        with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
            instance = AsyncMock()
            instance.retrieve = AsyncMock(return_value=internal)
            MockHybrid.return_value = instance

            with patch.object(
                pipeline, "_evaluate_confidence", new=AsyncMock(return_value="low")
            ):
                with patch.object(
                    pipeline, "_web_search_chunks", new=AsyncMock(return_value=web_chunks)
                ):
                    result = await pipeline.retrieve("test", top_k=10)

        assert result == web_chunks

    @pytest.mark.asyncio
    async def test_ambiguous_mixes_internal_and_web(self):
        """ambiguous 时混合内部和外部结果。"""
        from app.rag.adaptive.crag import CRAGPipeline

        pipeline = CRAGPipeline()
        internal = [_chunk(i, f"internal {i}") for i in range(6)]
        web_chunks = [_chunk(-i, f"web {i}") for i in range(1, 5)]

        with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
            instance = AsyncMock()
            instance.retrieve = AsyncMock(return_value=internal)
            MockHybrid.return_value = instance

            with patch.object(
                pipeline, "_evaluate_confidence", new=AsyncMock(return_value="ambiguous")
            ):
                with patch.object(
                    pipeline, "_web_search_chunks", new=AsyncMock(return_value=web_chunks)
                ):
                    result = await pipeline.retrieve("test", top_k=6)

        # 各取一半，各 3 个
        assert len(result) == 6
        chunk_ids = {c.chunk_id for c in result}
        assert any(cid >= 0 for cid in chunk_ids)   # 有内部结果
        assert any(cid < 0 for cid in chunk_ids)    # 有外部结果

    @pytest.mark.asyncio
    async def test_web_search_failure_falls_back_to_internal(self):
        """web 搜索失败时，low 置信度回退到内部结果。"""
        from app.rag.adaptive.crag import CRAGPipeline

        pipeline = CRAGPipeline()
        internal = [_chunk(1, "internal fallback")]

        with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
            instance = AsyncMock()
            instance.retrieve = AsyncMock(return_value=internal)
            MockHybrid.return_value = instance

            with patch.object(
                pipeline, "_evaluate_confidence", new=AsyncMock(return_value="low")
            ):
                with patch.object(
                    pipeline, "_web_search_chunks", new=AsyncMock(return_value=[])
                ):
                    result = await pipeline.retrieve("test", top_k=5)

        assert result == internal

    @pytest.mark.asyncio
    async def test_confidence_eval_error_defaults_to_ambiguous(self):
        """LLM 异常时置信度默认 ambiguous。"""
        from app.rag.adaptive.crag import CRAGPipeline

        pipeline = CRAGPipeline()
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=Exception("timeout"))

        with patch.object(pipeline, "_get_client", return_value=mock_client):
            confidence = await pipeline._evaluate_confidence(
                "test", [_chunk(1, "some content")]
            )

        assert confidence == "ambiguous"


# ─── AgenticRAGPipeline ───────────────────────────────────────────────────────

class TestAgenticRAGPipeline:
    """测试 Agentic RAG 降级路径。"""

    @pytest.mark.asyncio
    async def test_falls_back_to_hybrid_on_import_error(self):
        """ResearcherAgent import 失败时降级到 HybridRetriever。"""
        from app.rag.adaptive.agentic_rag import AgenticRAGPipeline

        pipeline = AgenticRAGPipeline()
        fallback_chunks = [_chunk(1, "hybrid fallback")]

        with patch.dict("sys.modules", {"app.agents.researcher": None}):
            with patch("app.rag.retrievers.HybridRetriever") as MockHybrid:
                instance = AsyncMock()
                instance.retrieve = AsyncMock(return_value=fallback_chunks)
                MockHybrid.return_value = instance

                result = await pipeline.retrieve("test query", top_k=5)

        assert result == fallback_chunks
