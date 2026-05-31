"""
Markdown 解析器
================

策略：用 markdown-it-py 拿到 token 流，按 H1/H2/H3 切 block，
保留 section_path 作为元数据。

为什么不直接用正则？
    - markdown-it-py 是 CommonMark 规范实现，能处理代码块、表格、
      嵌套列表等边缘情况
    - 比手写正则稳，且能拿到 heading level 信息

为什么 block 粒度选择 H2/H3？
    - H1 一般是文档标题，整篇用一次
    - H2/H3 是自然章节边界，颗粒度刚好够 chunk
    - H4+ 切得太细会丢上下文，留给后续 chunking 阶段细分
"""
from __future__ import annotations

from markdown_it import MarkdownIt

from app.rag.parsers.base import (
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    ParseError,
    register_parser,
)


class MarkdownParser(DocumentParser):
    supported_mimes = ("text/markdown", "text/x-markdown")
    supported_extensions = (".md", ".markdown", ".mdx")

    def __init__(self) -> None:
        # 启用 commonmark 全部特性 + 表格 + 删除线
        self._md = MarkdownIt("commonmark", {"html": False, "linkify": True}).enable(
            ["table", "strikethrough"]
        )

    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        try:
            text = data.decode("utf-8", errors="replace")
        except Exception as e:  # pragma: no cover - decode 几乎不会抛
            raise ParseError(f"Markdown 解码失败：{e}") from e

        tokens = self._md.parse(text)

        title: str | None = None
        blocks: list[ParsedBlock] = []
        section_stack: list[tuple[int, str]] = []  # (level, title)
        current_text: list[str] = []

        def flush() -> None:
            joined = "\n".join(current_text).strip()
            current_text.clear()
            if not joined or len(joined) < 20:
                return
            section_path = " > ".join(t for _, t in section_stack)
            metadata = {
                "section_path": section_path,
                "heading_level": section_stack[-1][0] if section_stack else 0,
            }
            blocks.append(ParsedBlock(text=joined, metadata=metadata))

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.type == "heading_open":
                # 切 block
                flush()
                level = int(tok.tag[1])  # h1 → 1
                # 下一个 inline token 是标题文本
                inline = tokens[i + 1] if i + 1 < len(tokens) else None
                heading_text = inline.content.strip() if inline else ""
                # 维护标题栈：弹出 ≥ 当前 level 的项再压栈
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, heading_text))
                if level == 1 and not title:
                    title = heading_text
                # 跳过 inline + heading_close
                i += 3
                continue
            elif tok.type == "inline":
                current_text.append(tok.content)
            elif tok.type in {"paragraph_close", "fence", "code_block"}:
                if tok.type in {"fence", "code_block"} and tok.content:
                    current_text.append(f"\n```\n{tok.content.strip()}\n```\n")
            elif tok.type == "paragraph_open":
                pass  # 段落开始，待 inline 累计
            i += 1

        flush()

        if not blocks:
            # 全文都没有标题 / 都是空段，兜底成单个 block
            stripped = text.strip()
            if not stripped:
                raise ParseError("Markdown 文档为空")
            blocks = [ParsedBlock(text=stripped, metadata={"section_path": ""})]

        return ParsedDocument(
            title=title,
            blocks=blocks,
            doc_meta={
                "format": "markdown",
                "source_filename": filename,
                "block_count": len(blocks),
            },
        )


register_parser(MarkdownParser())
