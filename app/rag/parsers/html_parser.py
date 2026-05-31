"""
HTML 解析器
=============

实现：BeautifulSoup4 + lxml/html.parser

策略：
    - 移除 script / style / nav / footer 等噪音
    - 保留 H1-H6 作为 section 边界
    - <pre><code> 作为代码块保留原文
"""
from __future__ import annotations

from bs4 import BeautifulSoup, NavigableString

from app.rag.parsers.base import (
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    ParseError,
    register_parser,
)

_NOISE_TAGS = ("script", "style", "noscript", "iframe", "nav", "footer", "form")


class HtmlParser(DocumentParser):
    supported_mimes = ("text/html", "application/xhtml+xml")
    supported_extensions = (".html", ".htm", ".xhtml")

    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        try:
            soup = BeautifulSoup(data, "html.parser")
        except Exception as e:
            raise ParseError(f"HTML 解析失败：{e}") from e

        for tag in soup(_NOISE_TAGS):
            tag.decompose()  # 从树中完全移除标签及其内容

        title_tag = soup.find("title")
        title: str | None = None
        if title_tag and title_tag.text:
            title = title_tag.text.strip()

        # 优先抓 main / article，没有再退回 body
        root = soup.find("main") or soup.find("article") or soup.body or soup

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

        # 简化：只取一层 children；嵌套的 div 用 get_text 拍平
        for child in root.descendants:  # 递归遍历所有后代节点（深度优先）
            if isinstance(child, NavigableString):
                continue
            name = child.name or ""
            if name.startswith("h") and len(name) == 2 and name[1].isdigit():
                flush()
                level = int(name[1])
                heading_text = child.get_text(strip=True)
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, heading_text))
                if level == 1 and not title:
                    title = heading_text
            elif name in {"p", "li", "blockquote"}:
                text = child.get_text(separator=" ", strip=True)
                if text:
                    current_text.append(text)
            elif name in {"pre", "code"}:
                text = child.get_text()
                if text and text.strip():
                    current_text.append(f"\n```\n{text.strip()}\n```\n")

        flush()

        # 兜底：descendants 没拿到（罕见），整体抓一次
        if not blocks:
            full = root.get_text(separator="\n", strip=True)
            if not full:
                raise ParseError("HTML 没有可提取的文本")
            blocks = [ParsedBlock(text=full, metadata={"section_path": ""})]

        return ParsedDocument(
            title=title,
            blocks=blocks,
            doc_meta={
                "format": "html",
                "source_filename": filename,
                "block_count": len(blocks),
            },
        )


register_parser(HtmlParser())
