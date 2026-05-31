"""
多格式解析器（Day 22）
======================

设计模式：策略模式 + 注册中心。
    - DocumentParser 是抽象接口
    - 子类按 MIME 类型注册
    - parse_bytes(filename, data) 自动派发

支持格式（Day 22）：
    .md / .markdown                 → MarkdownParser
    .pdf                            → PdfParser
    .docx                           → DocxParser
    .html / .htm                    → HtmlParser
    .txt / 纯文本                    → PlainTextParser

Day 23 扩展（不在本日实现）：
    .py / .ts / .java（代码 AST 切块）
"""
from app.rag.parsers.base import (  # noqa: F401
    DocumentParser,
    ParsedBlock,
    ParsedDocument,
    detect_parser,
    register_parser,
    list_supported_mimes,
)
# 触发各 parser 自动注册
from app.rag.parsers import (  # noqa: F401
    markdown_parser,
    pdf_parser,
    docx_parser,
    html_parser,
    plain_parser,
)
