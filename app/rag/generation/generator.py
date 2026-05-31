"""
RAG Generator（Day 30）
========================

完整的 RAG 生成管道：压缩 → 引用注入 → 生成 → 幻觉检测。

使用方式：
    generator = RAGGenerator()
    result = await generator.generate(query, chunks)
    # result.answer, result.citations, result.faithfulness

流式用法：
    async for token in generator.stream(query, chunks):
        print(token, end="", flush=True)
    # 流结束后可调用 generator.last_citations 获取引用
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Any

from app.rag.generation.context_compressor import ContextCompressor, CompressedContext
from app.rag.generation.citation_engine import CitationEngine, CitedChunk
from app.rag.generation.faithfulness_checker import FaithfulnessChecker, FaithfulnessResult

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """RAG 完整生成结果。"""

    answer: str
    citations: list[CitedChunk]
    faithfulness: FaithfulnessResult | None
    compressed_context: CompressedContext
    model: str


class RAGGenerator:
    """
    RAG 生成管道。

    组件：
        - ContextCompressor  : token 预算控制（默认 4000 tokens）
        - CitationEngine     : [N] 内联引用注入
        - FaithfulnessChecker: 幻觉检测（可关闭）
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_context_tokens: int = 4000,
        use_llm_compression: bool = False,
        check_faithfulness: bool = False,
        faithfulness_threshold: float = 0.5,
    ) -> None:
        """
        Args:
            model                   : 生成用 LLM
            max_context_tokens      : 上下文 token 预算
            use_llm_compression     : 是否用 LLM 做句子级精细压缩（慢）
            check_faithfulness      : 是否开启幻觉检测（每次生成多 1 次 LLM 调用）
            faithfulness_threshold  : 幻觉检测阈值
        """
        self._model = model
        self._compressor = ContextCompressor(
            max_tokens=max_context_tokens,
            model=model,
            use_llm_compression=use_llm_compression,
        )
        self._citation_engine = CitationEngine(model=model)
        self._faithfulness_checker = (
            FaithfulnessChecker(model=model, threshold=faithfulness_threshold)
            if check_faithfulness
            else None
        )
        self.last_citations: list[CitedChunk] = []  # 流式生成后可读取

    async def generate(
        self,
        query: str,
        chunks: list[Any],
    ) -> GenerationResult:
        """
        非流式完整生成。

        步骤：
            1. 压缩 chunks（token 预算控制）
            2. 调用 CitationEngine 生成带引用答案
            3. 可选：FaithfulnessChecker 幻觉检测
        """
        # Step 1：上下文压缩
        compressed = await self._compressor.compress(query, chunks)
        logger.debug(
            "[generator] 压缩: %d → %d chunks, %d tokens",
            compressed.original_chunk_count,
            compressed.compressed_chunk_count,
            compressed.token_count,
        )

        if not compressed.text:
            # 无上下文时直接用 LLM 直答
            answer = await self._direct_answer(query)
            return GenerationResult(
                answer=answer,
                citations=[],
                faithfulness=None,
                compressed_context=compressed,
                model=self._model,
            )

        # Step 2：带引用生成（传入压缩后的 chunk 子集）
        # 取与 compressed.chunk_ids 对应的原始 chunks
        selected_chunks = _select_chunks_by_ids(chunks, compressed.chunk_ids)
        answer, citations = await self._citation_engine.generate_with_citations(
            query, selected_chunks
        )

        # Step 3：幻觉检测（可选）
        faithfulness: FaithfulnessResult | None = None
        if self._faithfulness_checker is not None:
            faithfulness = await self._faithfulness_checker.check(
                answer, compressed.text
            )
            if not faithfulness.is_faithful:
                logger.warning(
                    "[generator] 幻觉警告: score=%.2f, unsupported=%d 句",
                    faithfulness.score,
                    len(faithfulness.unsupported),
                )

        return GenerationResult(
            answer=answer,
            citations=citations,
            faithfulness=faithfulness,
            compressed_context=compressed,
            model=self._model,
        )

    async def stream(
        self,
        query: str,
        chunks: list[Any],
    ) -> AsyncIterator[str]:
        """
        流式生成（yield token），生成完毕后 self.last_citations 可读。

        注意：流式模式下幻觉检测不自动触发（需要完整文本），
        调用方可在流结束后手动调用 faithfulness_checker.check()。
        """
        # 压缩
        compressed = await self._compressor.compress(query, chunks)
        selected_chunks = _select_chunks_by_ids(chunks, compressed.chunk_ids)

        # 流式生成
        full_text = ""
        async for token in self._citation_engine.stream_with_citations(
            query, selected_chunks
        ):
            full_text += token
            yield token

        # 生成完毕后解析引用
        self.last_citations = self._citation_engine.resolve_citations(
            full_text, selected_chunks
        )

    async def _direct_answer(self, query: str) -> str:
        """无上下文时直接调 LLM（不附带引用）。"""
        from openai import AsyncOpenAI
        from app.config import OPENAI_API_KEY, OPENAI_BASE_URL

        client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个问答助手，请直接回答问题。若不确定请说明。",
                },
                {"role": "user", "content": query},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()


def _select_chunks_by_ids(chunks: list[Any], ids: list[int]) -> list[Any]:
    """按 chunk_id 列表从原始 chunks 中选出对应子集（保持 ids 顺序）。"""
    id_to_chunk = {getattr(c, "chunk_id", -999): c for c in chunks}
    result = []
    for cid in ids:
        c = id_to_chunk.get(cid)
        if c is not None:
            result.append(c)
    # 如果 ids 里有找不到的（比如 parent chunk expand 后 id 变了），
    # 降级返回前 len(ids) 个原始 chunks
    if not result:
        return chunks[: len(ids)]
    return result
