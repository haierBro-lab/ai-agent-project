"""
上下文压缩（Day 30）
=====================

问题背景（Lost-in-the-Middle）：
    Liu et al. 2023 发现：LLM 在长 context 中对「中间位置」的内容记忆最差。
    把 10 个 chunk 全部塞给 LLM，效果往往不如精选 4-5 个相关 chunk。

本项目的上下文压缩策略：
    1. 相关性重排（Re-rank by score）：按 rerank_score 取 top-N
    2. LLM 摘要压缩（Extract relevant sentences）：
       让 LLM 从每个 chunk 里抽取与 query 最相关的句子（不是摘要整个 chunk）
    3. Token 预算控制：限制总 token 数（默认 4000 tokens）

简化版（不依赖 LongLLMLingua）：
    LongLLMLingua 是微软的论文级工具（要安装 llmlingua 包），
    本项目用 LLM prompt 近似其核心功能（sentence extraction）。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def _count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:
    def _count_tokens(text: str) -> int:
        return len(text) // 4  # 粗估


@dataclass
class CompressedContext:
    """压缩后的上下文。"""

    text: str                    # 压缩后的文本
    token_count: int             # token数量
    original_chunk_count: int    # 原始chunk数量
    compressed_chunk_count: int  # 压缩后chunk数量
    chunk_ids: list[int]         # 保留的chunk ID列表


class ContextCompressor:
    """上下文压缩器：从 chunk 列表中压缩出对回答 query 最有用的内容。"""

    def __init__(
        self,
        max_tokens: int = 4000,
        model: str = "gpt-4o-mini",
        use_llm_compression: bool = False,
    ) -> None:
        """
        Args:
            max_tokens           : 压缩后最大 token 数
            model                : LLM 句子抽取（use_llm_compression=True 时用）
            use_llm_compression  : 是否用 LLM 精细压缩（慢，每 chunk 1 次调用）
        """
        self.max_tokens = max_tokens
        self._model = model
        self.use_llm_compression = use_llm_compression
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def _extract_relevant_sentences(self, query: str, chunk_content: str) -> str:
        """LLM 从 chunk 中抽取与 query 最相关的句子（不是摘要）。"""
        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"从以下文档中抽取与「{query}」最相关的 2-3 句话。\n"
                        f"直接输出句子，不要解释，不要引号。\n\n"
                        f"文档：{chunk_content[:1500]}"
                    ),
                }
            ],
            temperature=0,
            max_tokens=300,
        )
        return resp.choices[0].message.content.strip()

    async def compress(
        self,
        query: str,
        chunks: list[Any],  # RetrievedChunk 或 RankedChunk
    ) -> CompressedContext:
        """压缩 chunk 列表。

        步骤：
            1. 按分数降序排列（如有 rerank_score 优先用）
            2. 贪婪填入 token 预算
            3. 可选 LLM 句子级压缩
        """
        if not chunks:
            return CompressedContext(
                text="",
                token_count=0,
                original_chunk_count=0,
                compressed_chunk_count=0,
                chunk_ids=[],
            )

        # 按分数排序（rerank_score > score）
        def _get_score(c: Any) -> float:
            rs = getattr(c, "rerank_score", None)
            return rs if rs is not None else getattr(c, "score", 0.0)

        sorted_chunks = sorted(chunks, key=_get_score, reverse=True)

        # LLM 句子级压缩（并发，慢）
        if self.use_llm_compression:
            sem = asyncio.Semaphore(5)

            async def _compress_one(chunk) -> tuple[Any, str]:
                async with sem:
                    compressed = await self._extract_relevant_sentences(
                        query, chunk.content
                    )
                    return chunk, compressed

            pairs = await asyncio.gather(*(_compress_one(c) for c in sorted_chunks))
            contents = [(c, compressed) for c, compressed in pairs]
        else:
            contents = [(c, c.content) for c in sorted_chunks]

        # 贪婪填入 token 预算
        selected_texts: list[str] = []
        selected_ids: list[int] = []
        total_tokens = 0

        for chunk, text in contents:
            tokens = _count_tokens(text)
            if total_tokens + tokens > self.max_tokens:
                break
            selected_texts.append(text)
            selected_ids.append(getattr(chunk, "chunk_id", -1))
            total_tokens += tokens

        final_text = "\n\n---\n\n".join(selected_texts)
        return CompressedContext(
            text=final_text,
            token_count=total_tokens,
            original_chunk_count=len(chunks),
            compressed_chunk_count=len(selected_texts),
            chunk_ids=selected_ids,
        )
