"""
Token-based Chunking（Day 23）
================================

精确按 token 数切块（tiktoken `cl100k_base`），保证不超 LLM 上下文窗口。

何时用：
    - 严格成本控制（按 token 计费）
    - 下游 LLM 上下文窗口窄（如 8k）
    - 需要稳定的 chunk 长度做 batch embedding 配额估算

实现：
    用 RecursiveCharacterTextSplitter.from_tiktoken_encoder()——LangChain
    内置组合：递归切 + tiktoken 计长。比纯 TokenTextSplitter 更智能
    （会保留段落边界，不是硬切 token）。
"""
from __future__ import annotations

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.parsers.base import ParsedDocument
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    make_chunk,
    register_strategy,
)


class TokenChunkingStrategy(ChunkingStrategy):
    name = "token"
    label = "Token 精确切块"
    description = "tiktoken cl100k_base 计数，严格控制单块 token；适合上下文窗口受限场景"
    default_options = {
        "chunk_tokens": 400,
        "chunk_overlap_tokens": 40,
        "encoding_name": "cl100k_base",
    }

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        chunk_tokens: int = 400,
        chunk_overlap_tokens: int = 40,
        encoding_name: str = "cl100k_base",
        **_: Any,
    ) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=encoding_name,
            chunk_size=chunk_tokens,
            chunk_overlap=chunk_overlap_tokens,
        )

        chunks: list[Chunk] = []
        counter = 0

        for block in parsed.blocks:
            if not block.text.strip():
                continue

            for sub in splitter.split_text(block.text):
                section_path = block.metadata.get("section_path", "")
                base_meta = {
                    **block.metadata,
                    "chunk_tokens": chunk_tokens,
                    "chunk_overlap_tokens": chunk_overlap_tokens,
                }
                if parsed.doc_meta.get("source_filename"):
                    base_meta["source_filename"] = parsed.doc_meta[
                        "source_filename"
                    ]

                chunk = make_chunk(
                    chunk_index=counter,
                    raw_content=sub,
                    section_path=section_path,
                    base_metadata=base_meta,
                    strategy_name=self.name,
                )
                if chunk is None:
                    continue
                chunks.append(chunk)
                counter += 1

        return chunks


register_strategy(TokenChunkingStrategy())
