"""
Day 22 单元测试 · Parsers
==========================

不接外部 API，纯 IO 解析。
"""
from __future__ import annotations

import pytest

from app.rag.parsers import detect_parser, list_supported_mimes
from app.rag.parsers.base import ParseError


# ---------------- 注册中心 ----------------


def test_supported_mimes_not_empty():
    """注册中心至少有 5 种 MIME。"""
    mimes = list_supported_mimes()
    assert len(mimes) >= 5
    assert "text/markdown" in mimes
    assert "application/pdf" in mimes


def test_detect_parser_by_extension():
    """按扩展名找 parser。"""
    parser, mime = detect_parser("foo.md")
    assert "markdown" in parser.__class__.__name__.lower()
    assert mime in {"text/markdown", "text/x-markdown"}


def test_detect_parser_by_mime_priority():
    """显式 MIME 优先于扩展名。"""
    parser, mime = detect_parser("foo.txt", "text/markdown")
    assert "markdown" in parser.__class__.__name__.lower()


def test_detect_parser_fallback_to_plaintext():
    """无扩展名 + 无 MIME → 兜底纯文本。"""
    parser, mime = detect_parser(None)
    assert mime == "text/plain"


# ---------------- Markdown ----------------


def test_markdown_parser_extracts_sections():
    md = """# 标题1

引言段落。

## 章节A

A 内容很长，超过 20 个字符触发切块。这里是 A 章节的正文段落，包含一些细节。

## 章节B

B 内容也足够长，包含足够多的字符以通过最小长度过滤。这里是 B 段落的正文。
"""
    from app.rag.parsers.markdown_parser import MarkdownParser

    parsed = MarkdownParser().parse(md.encode("utf-8"), filename="test.md")
    assert parsed.title == "标题1"
    assert len(parsed.blocks) >= 2
    section_paths = [b.metadata.get("section_path") for b in parsed.blocks]
    assert any("章节A" in p for p in section_paths)
    assert any("章节B" in p for p in section_paths)


def test_markdown_parser_empty_raises():
    from app.rag.parsers.markdown_parser import MarkdownParser

    with pytest.raises(ParseError):
        MarkdownParser().parse(b"")


# ---------------- HTML ----------------


def test_html_parser_strips_noise():
    html = """<!DOCTYPE html>
<html>
<head><title>页面标题</title></head>
<body>
  <nav>导航导航导航导航导航导航导航导航</nav>
  <script>alert('noise');</script>
  <main>
    <h1>主标题</h1>
    <p>正文段落足够长才能进 block，至少二十个字符以上。</p>
    <h2>子标题</h2>
    <p>子段落正文也足够长，包含多个汉字以满足最小长度。</p>
  </main>
</body>
</html>"""
    from app.rag.parsers.html_parser import HtmlParser

    parsed = HtmlParser().parse(html.encode("utf-8"), filename="test.html")
    # nav / script 不应该出现
    full_text = "\n".join(b.text for b in parsed.blocks)
    assert "导航" not in full_text
    assert "alert" not in full_text
    assert "正文段落" in full_text
    assert parsed.title in {"页面标题", "主标题"}


# ---------------- 纯文本 ----------------


def test_plain_parser_handles_gbk():
    from app.rag.parsers.plain_parser import PlainTextParser

    text = "中文段落一，超过二十字符的内容才能进 block 否则会被过滤掉。\n\n中文段落二，也是要够长。"
    parsed = PlainTextParser().parse(text.encode("gb18030"), filename="x.txt")
    assert len(parsed.blocks) >= 1
    assert "中文" in parsed.blocks[0].text


def test_plain_parser_empty_raises():
    from app.rag.parsers.plain_parser import PlainTextParser

    with pytest.raises(ParseError):
        PlainTextParser().parse(b"")
