"""
PDF 解析器
============

实现：pypdf（纯 Python，零原生依赖，体积小）

为什么不用 unstructured？
    - unstructured 体积巨大（~200MB 模型），Day 22 先跑通流水线
    - Day 32 加多模态时再切到 unstructured-inference 拿表格 + 图片

颗粒度策略：
    - 一页 PDF = 一个 ParsedBlock
    - metadata.page_no 记录页码（前端 citation 跳转用）
    - 跨页段落由后续 chunking 阶段处理
"""
from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.rag.parsers.base import (
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    ParseError,
    register_parser,
)


class PdfParser(DocumentParser):
    supported_mimes = ("application/pdf",)
    supported_extensions = (".pdf",)

    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        try:
            reader = PdfReader(BytesIO(data))
        except PdfReadError as e:
            raise ParseError(f"PDF 解析失败：{e}") from e

        if reader.is_encrypted:
            try:
                # 尝试空密码
                if reader.decrypt("") == 0:
                    raise ParseError("PDF 已加密，无法解析")
            except NotImplementedError:
                raise ParseError("PDF 使用了不支持的加密算法")

        title = (
            (reader.metadata.title if reader.metadata else None)
            or (filename.rsplit(".", 1)[0] if filename else None)
        )

        blocks: list[ParsedBlock] = []
        for page_idx, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as e:  # pypdf 偶尔会在某些页面抛
                # 单页失败不影响整体，跳过即可
                blocks.append(
                    ParsedBlock(
                        text="",
                        metadata={
                            "page_no": page_idx + 1,
                            "extract_error": str(e)[:200],
                        },
                    )
                )
                continue

            text = text.strip()
            if not text:
                continue

            blocks.append(
                ParsedBlock(
                    text=text,
                    metadata={
                        "page_no": page_idx + 1,
                    },
                )
            )

        # 过滤空 block
        blocks = [b for b in blocks if b.text.strip()]
        if not blocks:
            raise ParseError("PDF 没有可提取的文本（可能是扫描件，需要 OCR）")

        return ParsedDocument(
            title=title,
            blocks=blocks,
            doc_meta={
                "format": "pdf",
                "source_filename": filename,
                "page_count": len(reader.pages),
                "block_count": len(blocks),
            },
        )


register_parser(PdfParser())
