"""
Late Chunking（Day 23）
=========================

学术原版（Jina AI 2024-08）：
    1. 整篇文档先用 long-context embedding model 编码，得到 token-level
       embeddings
    2. 按 chunk 边界对 token embeddings 做 mean pooling
    3. 每个 chunk embedding 都"看过"整篇文档，因此保留长程语义

工程版（本实现，因为 OpenAI text-embedding-3-small 不暴露 token-level）：
    采用 **Contextual Prepending**（Anthropic 2024-09 Contextual Retrieval
    论文同思路）：
    1. 切块（默认 Recursive）
    2. 每个 chunk 在 embedding 前拼接：
       - doc_title
       - 自动抽取的 doc-level summary（前 200 字符）
       - section_path
       - chunk 正文
    3. 这样 embedding 包含全局上下文，跨章节代词指代不会丢

学术版 vs 工程版差异（面试谈点）：
    - 学术版：算 1 次大 embedding + 多次 mean pooling，存储仍是一份 embedding
    - 工程版：算 N 次 embedding（每个 chunk 一次），但每次输入都带全局 context
    - 工程版的劣势：embedding 输入变长，按 token 计费成本上升 ~30%
    - 工程版的优势：与现有 OpenAI/任何主流 embedding API 兼容，无需切模型

何时用：
    - 文档存在大量代词、跨段引用（合同、长篇论述）
    - 召回率比成本更重要
"""
from __future__ import annotations

import logging
from typing import Any

from app.rag.parsers.base import ParsedDocument
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    compute_chunk_hash,
    count_tokens,
    register_strategy,
)
from app.rag.strategies.recursive_chunking import RecursiveChunkingStrategy

logger = logging.getLogger(__name__)


def _extract_doc_context(parsed: ParsedDocument, max_chars: int) -> str:
    """从 ParsedDocument 抽取一段 doc-level context（不调 LLM）。

    逻辑：
        - 优先用 doc_meta.description（如果 parser 有抽到）
        - 其次取前几个 block 拼起来截断
    """
    desc = parsed.doc_meta.get("description")
    if desc and isinstance(desc, str):
        return desc[:max_chars].strip()

    # 拼前几个 block，取前 max_chars 字符
    parts: list[str] = []
    total = 0
    for block in parsed.blocks:
        text = block.text.strip()
        if not text:
            continue
        parts.append(text)
        total += len(text)
        if total >= max_chars:
            break
    return "\n".join(parts)[:max_chars].strip()


class LateChunkingStrategy(ChunkingStrategy):
    name = "late"
    label = "Late Chunking（上下文化）"
    description = "切块后给每块拼接全局上下文（doc title + summary）再 embed；保留长程语义，OpenAI API 兼容版"
    default_options = {
        "chunk_size": 500,
        "chunk_overlap": 50,
        "doc_context_chars": 200,
        "include_section_path": True,
    }

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        doc_context_chars: int = 200,
        include_section_path: bool = True,
        **_: Any,
    ) -> list[Chunk]:
        # 1. 先按 Recursive 切出 base chunks
        base_strategy = RecursiveChunkingStrategy()
        base_chunks = await base_strategy.chunk(
            parsed,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not base_chunks:
            return []

        # 2. 抽取 doc-level context（不调 LLM，用文档前几段兜底）
        doc_context = _extract_doc_context(parsed, doc_context_chars)
        doc_title = parsed.title or parsed.doc_meta.get("source_filename", "")

        # 3. 给每个 chunk 重写 content：拼 doc context + section_path + 原文
        new_chunks: list[Chunk] = []
        for c in base_chunks:
            section_path = c.metadata.get("section_path", "")
            # 注意：原 RecursiveChunking 已经把 section_path 拼到了 content
            # 头部，这里我们把它剥出来重新组装更可控
            original_body = self._strip_section_prefix(c.content, section_path)

            preamble_parts: list[str] = []
            if doc_title:
                preamble_parts.append(f"[文档] {doc_title}")
            if doc_context:
                preamble_parts.append(f"[全文摘要] {doc_context}")
            if include_section_path and section_path:
                preamble_parts.append(f"[章节] {section_path}")

            preamble = "\n".join(preamble_parts)
            new_content = (
                f"{preamble}\n\n{original_body}" if preamble else original_body
            )

            c.content = new_content
            c.content_hash = compute_chunk_hash(new_content)
            c.token_count = count_tokens(new_content)
            c.metadata["strategy"] = self.name
            c.metadata["is_contextual"] = True
            c.metadata["doc_context_chars"] = doc_context_chars
            new_chunks.append(c)

        return new_chunks

    @staticmethod
    def _strip_section_prefix(content: str, section_path: str) -> str:
        """如果 content 头部有 section_path 前缀（recursive 默认拼了），剥掉。"""
        if not section_path:
            return content
        prefix = f"{section_path}\n\n"
        if content.startswith(prefix):
            return content[len(prefix) :]
        return content


register_strategy(LateChunkingStrategy())
