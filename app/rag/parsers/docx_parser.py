"""
DOCX 解析器
=============

实现：python-docx

颗粒度策略：
    - Heading 段落作为 section 边界（保留 section_path）
    - 表格被序列化为 Markdown 表格嵌入到当前 block 文本中
    - 段落级 metadata：style_name（用于过滤封面页 / 目录等）
"""
from __future__ import annotations

from io import BytesIO

from docx import Document  # python-docx 包名
from docx.opc.exceptions import PackageNotFoundError

from app.rag.parsers.base import (
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    ParseError,
    register_parser,
)


class DocxParser(DocumentParser):
    supported_mimes = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    supported_extensions = (".docx",)

    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        # 将字节流转换为类文件对象
        try:
            doc = Document(BytesIO(data))
        except PackageNotFoundError as e:
            raise ParseError(f"DOCX 文件损坏：{e}") from e
        except Exception as e:
            raise ParseError(f"DOCX 解析失败：{e}") from e

        title: str | None = None
        blocks: list[ParsedBlock] = []
        section_stack: list[tuple[int, str]] = []
        current_text: list[str] = []

        def flush() -> None:
            joined = "\n".join(current_text).strip()
            current_text.clear()
            if not joined or len(joined) < 20:
                return
            section_path = " > ".join(t for _, t in section_stack)
            blocks.append(
                ParsedBlock(
                    text=joined,
                    metadata={
                        "section_path": section_path,
                        "heading_level": (
                            section_stack[-1][0] if section_stack else 0
                        ),
                    },
                )
            )

        # 遍历段落 + 表格（保持文档原始顺序需要 iter body，简化版按段落+表格分别处理）
        for para in doc.paragraphs:
            text = (para.text or "").strip()
            if not text:
                continue
            style = (para.style.name if para.style else "") or ""
            if style.startswith("Heading"):
                flush()  # 遇到新标题先保存之前的块
                # Heading 1 → level 1
                try:
                    level = int(style.replace("Heading", "").strip() or "1")
                except ValueError:
                    level = 1
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, text))
                if level == 1 and not title:
                    title = text
                continue

            current_text.append(text)

        # 表格 → markdown 风格
        for table in doc.tables:
            rows: list[str] = []
            for r_idx, row in enumerate(table.rows):
                cells = [(c.text or "").replace("\n", " ").strip() for c in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows.append("|" + "|".join("---" for _ in cells) + "|")
            current_text.append("\n".join(rows))

        flush()

        if not blocks:
            raise ParseError("DOCX 没有可提取的文本")

        if not title and filename:
            title = filename.rsplit(".", 1)[0]

        return ParsedDocument(
            title=title,
            blocks=blocks,
            doc_meta={
                "format": "docx",
                "source_filename": filename,
                "block_count": len(blocks),
                "table_count": len(doc.tables),
            },
        )


register_parser(DocxParser())
