"""
Recursive Character Chunking（Day 23）
========================================

事实标准默认策略——LangChain `RecursiveCharacterTextSplitter`。
中文友好分隔符链：段落 → 行 → 中英文句号 → 逗号 → 空格 → 字符。

何时用：
    - 通用兜底，覆盖 80% 业务场景
    - 不知道选啥就用它

何时不用：
    - 严格按 token 配额 → 用 token 策略
    - Markdown 想保留 section 边界 → 用 markdown 策略
    - 长文档需要全局语义 → 用 semantic / late 策略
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

# 中英混合友好的分隔符优先级链
_CHINESE_FRIENDLY_SEPARATORS = [
    "\n\n", "\n",
    "。", "！", "？",
    ". ", "! ", "? ",
    "；", "; ",
    "，", ", ",
    " ", "",
]


class RecursiveChunkingStrategy(ChunkingStrategy):
    name = "recursive"
    label = "递归字符切块（默认）"
    description = "按段落→句子→词→字符递归切，中文友好；通用兜底"
    default_options = {
        "chunk_size": 500,
        "chunk_overlap": 50,
    }

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        **_: Any,
    ) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=_CHINESE_FRIENDLY_SEPARATORS,
            keep_separator=True,
            length_function=len,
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
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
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


register_strategy(RecursiveChunkingStrategy())
