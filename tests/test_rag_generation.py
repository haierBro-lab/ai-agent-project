"""
Day 30：Generation 层测试
==========================

覆盖：ContextCompressor / CitationEngine / FaithfulnessChecker / RAGGenerator
所有 LLM 调用和 tiktoken 全部 mock。
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.rag.retrievers.base import RetrievedChunk


# ─── 辅助工厂 ────────────────────────────────────────────────────────────────

def _chunk(chunk_id: int, content: str, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        content=content,
        score=score,
        meta={"url": f"https://example.com/doc/{chunk_id}"},
        retriever="dense",
        rank=chunk_id,
    )


def _llm_resp(content: str):
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ─── ContextCompressor ───────────────────────────────────────────────────────

class TestContextCompressor:

    @pytest.mark.asyncio
    async def test_empty_chunks_returns_empty(self):
        """空 chunk 列表直接返回空 CompressedContext。"""
        from app.rag.generation.context_compressor import ContextCompressor
        compressor = ContextCompressor(max_tokens=4000)
        result = await compressor.compress("query", [])
        assert result.text == ""
        assert result.token_count == 0
        assert result.original_chunk_count == 0

    @pytest.mark.asyncio
    async def test_greedy_fill_respects_token_budget(self):
        """贪婪填入时不超过 token 预算。"""
        from app.rag.generation.context_compressor import ContextCompressor

        # 每个 chunk 约 100 tokens（content 400 字符，粗估 100 tokens）
        chunks = [_chunk(i, "A" * 400) for i in range(10)]
        # 预算 250 tokens，只能填 2 个
        compressor = ContextCompressor(max_tokens=250)

        # mock _count_tokens 返回固定 100
        with patch("app.rag.generation.context_compressor._count_tokens", return_value=100):
            result = await compressor.compress("query", chunks)

        assert result.compressed_chunk_count == 2
        assert result.token_count == 200  # 2 × 100

    @pytest.mark.asyncio
    async def test_sort_by_rerank_score_first(self):
        """有 rerank_score 时按 rerank_score 降序排列。"""
        from app.rag.generation.context_compressor import ContextCompressor
        from app.rag.rerankers.base import RankedChunk

        chunks = [
            RankedChunk(
                chunk_id=i, document_id=1, content=f"content {i}",
                score=0.5, meta={}, retriever="dense", rank=i, rerank_score=float(i) / 10
            )
            for i in range(5)
        ]
        compressor = ContextCompressor(max_tokens=100000)

        with patch("app.rag.generation.context_compressor._count_tokens", return_value=10):
            result = await compressor.compress("query", chunks)

        # chunk_ids 应按 rerank_score 降序（4,3,2,1,0）
        assert result.chunk_ids[0] == 4
        assert result.chunk_ids[-1] == 0

    @pytest.mark.asyncio
    async def test_llm_compression_calls_extract_sentences(self):
        """use_llm_compression=True 时，每个 chunk 调一次 _extract_relevant_sentences。"""
        from app.rag.generation.context_compressor import ContextCompressor

        chunks = [_chunk(i, f"full content {i}") for i in range(3)]
        compressor = ContextCompressor(max_tokens=100000, use_llm_compression=True)

        call_count = 0

        async def _fake_extract(query, content):
            nonlocal call_count
            call_count += 1
            return f"extracted from {content[:10]}"

        with patch.object(compressor, "_extract_relevant_sentences", side_effect=_fake_extract):
            with patch("app.rag.generation.context_compressor._count_tokens", return_value=10):
                result = await compressor.compress("query", chunks)

        assert call_count == 3
        assert result.compressed_chunk_count == 3


# ─── CitationEngine ───────────────────────────────────────────────────────────

class TestCitationEngine:

    def test_build_context_block_numbers_chunks(self):
        """_build_context_block 给每个 chunk 加 [N] 编号。"""
        from app.rag.generation.citation_engine import _build_context_block

        chunks = [_chunk(10, "first content"), _chunk(20, "second content")]
        text, ref_map = _build_context_block(chunks)
        assert "[1]" in text
        assert "[2]" in text
        assert ref_map[1].chunk_id == 10
        assert ref_map[2].chunk_id == 20

    def test_extract_citation_numbers(self):
        """_extract_citation_numbers 从文本中正确提取唯一引用编号。"""
        from app.rag.generation.citation_engine import _extract_citation_numbers

        text = "结果显示[1]这是正确的。另见[3]和[1]（重复）。"
        numbers = _extract_citation_numbers(text)
        assert numbers == [1, 3]  # 去重、保持首次出现顺序

    def test_resolve_citations_skips_hallucinated_refs(self):
        """LLM 幻觉出 [99] 时不应崩溃，只跳过。"""
        from app.rag.generation.citation_engine import CitationEngine

        engine = CitationEngine()
        chunks = [_chunk(1, "content one"), _chunk(2, "content two")]
        cited = engine.resolve_citations("答案[1]和[99]。", chunks)
        assert len(cited) == 1
        assert cited[0].ref_number == 1
        assert cited[0].chunk_id == 1

    @pytest.mark.asyncio
    async def test_generate_with_citations_returns_text_and_refs(self):
        """generate_with_citations 返回答案文本和引用列表。"""
        from app.rag.generation.citation_engine import CitationEngine

        engine = CitationEngine()
        chunks = [_chunk(5, "RAG 是检索增强生成")]

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_llm_resp("RAG 是检索增强生成[1]，效果很好。")
        )

        with patch.object(engine, "_get_client", return_value=mock_client):
            answer, cited = await engine.generate_with_citations("什么是 RAG？", chunks)

        assert "[1]" in answer
        assert len(cited) == 1
        assert cited[0].chunk_id == 5


# ─── FaithfulnessChecker ─────────────────────────────────────────────────────

class TestFaithfulnessChecker:

    @pytest.mark.asyncio
    async def test_empty_answer_returns_faithful(self):
        """空答案直接返回 faithful（score=1.0）。"""
        from app.rag.generation.faithfulness_checker import FaithfulnessChecker

        checker = FaithfulnessChecker()
        result = await checker.check("", "some context")
        assert result.is_faithful is True
        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_parse_supported_unsupported(self):
        """正确解析 SUPPORTED/UNSUPPORTED 比例计算 score。"""
        from app.rag.generation.faithfulness_checker import FaithfulnessChecker

        checker = FaithfulnessChecker(threshold=0.5)

        raw_json = """[
            {"sentence": "RAG 是检索增强生成", "verdict": "SUPPORTED"},
            {"sentence": "RAG 由 Google 发明", "verdict": "UNSUPPORTED"},
            {"sentence": "RAG 提升准确性", "verdict": "SUPPORTED"}
        ]"""

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_llm_resp(raw_json)
        )

        with patch.object(checker, "_get_client", return_value=mock_client):
            result = await checker.check("答案文本", "上下文文本")

        assert result.score == pytest.approx(2 / 3, rel=1e-3)
        assert len(result.supported) == 2
        assert len(result.unsupported) == 1
        assert result.is_faithful is True  # 2/3 >= 0.5

    @pytest.mark.asyncio
    async def test_all_unsupported_marks_unfaithful(self):
        """全部 UNSUPPORTED → is_faithful=False。"""
        from app.rag.generation.faithfulness_checker import FaithfulnessChecker

        checker = FaithfulnessChecker(threshold=0.5)

        raw_json = """[
            {"sentence": "s1", "verdict": "UNSUPPORTED"},
            {"sentence": "s2", "verdict": "UNSUPPORTED"}
        ]"""

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_llm_resp(raw_json)
        )

        with patch.object(checker, "_get_client", return_value=mock_client):
            result = await checker.check("幻觉答案", "上下文")

        assert result.is_faithful is False
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_llm_failure_defaults_to_faithful(self):
        """LLM 调用失败时不报错，默认 faithful（避免阻断生成流程）。"""
        from app.rag.generation.faithfulness_checker import FaithfulnessChecker

        checker = FaithfulnessChecker()

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=Exception("network error")
        )

        with patch.object(checker, "_get_client", return_value=mock_client):
            result = await checker.check("some answer", "some context")

        assert result.is_faithful is True


# ─── RAGGenerator ─────────────────────────────────────────────────────────────

class TestRAGGenerator:

    @pytest.mark.asyncio
    async def test_generate_without_faithfulness(self):
        """基本生成流程（不开启幻觉检测）。"""
        from app.rag.generation.generator import RAGGenerator

        chunks = [_chunk(1, "RAG 检索增强生成内容")]
        generator = RAGGenerator(check_faithfulness=False)

        with patch.object(
            generator._compressor, "compress",
            new=AsyncMock(return_value=_make_compressed(chunks))
        ):
            with patch.object(
                generator._citation_engine,
                "generate_with_citations",
                new=AsyncMock(return_value=("答案[1]", []))
            ):
                result = await generator.generate("query", chunks)

        assert result.answer == "答案[1]"
        assert result.faithfulness is None

    @pytest.mark.asyncio
    async def test_generate_no_context_calls_direct_answer(self):
        """压缩后无内容时，走直接回答路径。"""
        from app.rag.generation.generator import RAGGenerator
        from app.rag.generation.context_compressor import CompressedContext

        generator = RAGGenerator()
        empty_compressed = CompressedContext(
            text="", token_count=0,
            original_chunk_count=0, compressed_chunk_count=0, chunk_ids=[]
        )

        with patch.object(
            generator._compressor, "compress",
            new=AsyncMock(return_value=empty_compressed)
        ):
            with patch.object(
                generator, "_direct_answer",
                new=AsyncMock(return_value="直接回答无上下文")
            ):
                result = await generator.generate("query", [])

        assert result.answer == "直接回答无上下文"
        assert result.citations == []


def _make_compressed(chunks):
    """辅助：构造 CompressedContext。"""
    from app.rag.generation.context_compressor import CompressedContext
    return CompressedContext(
        text="\n\n---\n\n".join(c.content for c in chunks),
        token_count=100,
        original_chunk_count=len(chunks),
        compressed_chunk_count=len(chunks),
        chunk_ids=[c.chunk_id for c in chunks],
    )
