"""
Markdown Header-aware Chunking（Day 23）
==========================================

按 H1-H6 标题切，保留 section 完整性（同一节内容不跨 chunk 拆开）。

何时用：
    - 文档明显的 markdown 结构（README / 技术文档 / Wiki）
    - 用户希望按章节召回（"那一节讲了什么"）
    - 检索时希望返回完整段落而非碎句

实现两层：
    1. Markdown 文本走 `MarkdownHeaderTextSplitter` 拆出 (heading_path, body)
    2. 每个 body 仍可能很长，再用 RecursiveCharacterTextSplitter 二次切
       （chunk_size 默认设到 800，比 recursive 大——给 section 多点空间）

注意：
    - parser 已经在 markdown_parser 阶段把 H1-H6 提到 metadata.section_path
      了。本策略**不重复解析 markdown AST**，而是把 ParsedDocument 还原成
      纯文本再走 MarkdownHeaderTextSplitter——这样无论上游是 .md / .docx
      （docx 转 markdown）还是其他格式都能用。
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.rag.parsers.base import ParsedDocument
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    make_chunk,
    register_strategy,
)

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
]


class MarkdownChunkingStrategy(ChunkingStrategy):
    name = "markdown"
    label = "Markdown 标题感知"
    description = "按 H1-H4 切块，保留章节完整性；超长章节再二次递归切"
    default_options = {
        "chunk_size": 800,
        "chunk_overlap": 80,
    }

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 80,
        **_: Any,
    ) -> list[Chunk]:
        # 把 parsed.blocks 还原成 markdown 文本（block 间用空行分隔）
        full_text = self._reconstruct_markdown(parsed)

        # 第一层：按 header 拆
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_DEFAULT_HEADERS,
            strip_headers=False,  # 保留 # 标记，让二级切块能识别上下文
        )
        try:
            header_docs = header_splitter.split_text(full_text)
        except Exception as e:  # pragma: no cover
            logger.warning(
                "[markdown chunking] split_text 失败 %s，回退到全文一段", e
            )
            header_docs = []

        # 第二层：每个 section 再用递归切（防超长）
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        chunks: list[Chunk] = []
        counter = 0

        if not header_docs:
            # 没有 header，整篇当一个 section 走 recursive
            for sub in recursive_splitter.split_text(full_text):
                base_meta = {"chunk_size": chunk_size}
                if parsed.doc_meta.get("source_filename"):
                    base_meta["source_filename"] = parsed.doc_meta[
                        "source_filename"
                    ]
                chunk = make_chunk(
                    chunk_index=counter,
                    raw_content=sub,
                    section_path=None,
                    base_metadata=base_meta,
                    strategy_name=self.name,
                )
                if chunk is None:
                    continue
                chunks.append(chunk)
                counter += 1
            return chunks

        for doc in header_docs:
            # MarkdownHeaderTextSplitter 返回的是 langchain Document
            section_path = self._build_section_path(doc.metadata)
            for sub in recursive_splitter.split_text(doc.page_content):
                base_meta = {
                    "chunk_size": chunk_size,
                    "header_metadata": dict(doc.metadata),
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

    @staticmethod
    def _reconstruct_markdown(parsed: ParsedDocument) -> str:
        """把 ParsedDocument.blocks 还原成 markdown 文本。

        如果 block.metadata 里有 heading_level + heading_text，就重建标题；
        没有就当成普通段落。
        """
        parts: list[str] = []
        for b in parsed.blocks:
            heading_level = b.metadata.get("heading_level")
            heading_text = b.metadata.get("heading_text")
            if heading_level and heading_text:
                parts.append(f"{'#' * int(heading_level)} {heading_text}")
            if b.text.strip():
                parts.append(b.text.strip())
        return "\n\n".join(parts)

    @staticmethod
    def _build_section_path(meta: dict[str, Any]) -> str:
        """从 MarkdownHeaderTextSplitter 的 metadata 拼 section_path。"""
        parts: list[str] = []
        for key in ("h1", "h2", "h3", "h4"):
            val = meta.get(key)
            if val:
                parts.append(str(val))
        return " > ".join(parts)


register_strategy(MarkdownChunkingStrategy())
