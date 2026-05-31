"""
纯文本兜底解析器
=================

任何不识别的内容都会落到这里。按空行切 block，每个 block 至少 20 字。
"""
from __future__ import annotations

import re

from app.rag.parsers.base import (
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    ParseError,
    register_parser,
)

_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


class PlainTextParser(DocumentParser):
    supported_mimes = ("text/plain", "application/octet-stream")
    supported_extensions = (".txt", ".log")

    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        # 多编码兜底：utf-8 → gbk → latin-1
        text: str | None = None
        for enc in ("utf-8", "gb18030", "latin-1"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ParseError("文本解码失败（utf-8 / gb18030 / latin-1 均失败）")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        chunks = _BLANK_LINES_RE.split(text)
        blocks = [
            ParsedBlock(text=c.strip(), metadata={})
            for c in chunks
            if len(c.strip()) >= 20
        ]
        if not blocks:
            stripped = text.strip()
            if not stripped:
                raise ParseError("纯文本为空")
            blocks = [ParsedBlock(text=stripped, metadata={})]

        title = filename.rsplit(".", 1)[0] if filename else None

        return ParsedDocument(
            title=title,
            blocks=blocks,
            doc_meta={
                "format": "plain",
                "source_filename": filename,
                "block_count": len(blocks),
            },
        )


register_parser(PlainTextParser())
