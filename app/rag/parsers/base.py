"""
解析器接口 + 注册中心
通过注册中心实现可扩展的文档解析能力。
=====================

为什么用注册模式而不是 if/elif？
    - 新增格式只需添加 parser + 一行 register_parser，符合开闭原则
    - 测试时可以单独 mock 某个 parser
    - Day 32 多模态时（图片/表格）可以无侵入扩展

ParsedDocument vs ParsedBlock：
    - ParsedDocument 是「整个文件」的解析结果
    - ParsedBlock 是「文件内的一段」（段落 / 章节 / PDF 单页）
    - 后续 chunking 阶段会进一步把 block 切成更细的 chunk
"""
from __future__ import annotations

import mimetypes
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# 数据模型（Data Classes）
@dataclass
class ParsedBlock:
    """文档内的一段（段落 / 章节 / 页）。

    text:     纯文本内容
    metadata: 块级元数据（section_path / page_no / heading_level 等）
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """一个文件的完整解析结果。

    title:      文档标题（从 H1 / 文件名提取）
    blocks:     按出现顺序排列的 blocks
    doc_meta:   文档级元数据（mime_type / page_count / word_count 等）
    """

    title: str | None
    blocks: list[ParsedBlock]  # 按顺序排列的文档块
    doc_meta: dict[str, Any] = field(default_factory=dict)


# 抽象基类
class DocumentParser(ABC):
    """所有 parser 的抽象基类。"""

    #: 该 parser 支持的 MIME 类型集合，用于注册中心派发
    supported_mimes: tuple[str, ...] = ()
    #: 该 parser 支持的扩展名（小写带点，如 ".pdf"）
    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, data: bytes, filename: str | None = None) -> ParsedDocument:
        """解析字节流为 ParsedDocument。

        子类实现要点：
            - 不要抛 ValueError 用于流程控制；用专门的 ParseError
            - blocks 至少要有一个非空 text
            - 不要在 parser 里做 chunking（chunking 阶段统一处理）
        """


class ParseError(Exception):
    """解析失败的统一异常类型，便于流水线区分『解析阶段错』vs 其他错。"""


# ---------------- 注册中心 ----------------

# 注册表结构
_PARSERS_BY_MIME: dict[str, DocumentParser] = {}
_PARSERS_BY_EXT: dict[str, DocumentParser] = {}


# 注册函数
def register_parser(parser: DocumentParser) -> None:
    """注册一个 parser 实例到注册中心。

    各 parser 模块在 import 时调用本函数自注册。
    """
    for mime in parser.supported_mimes:
        _PARSERS_BY_MIME[mime.lower()] = parser
    for ext in parser.supported_extensions:
        _PARSERS_BY_EXT[ext.lower()] = parser


# 派发器
def detect_parser(
    filename: str | None,
    mime_type: str | None = None,
) -> tuple[DocumentParser, str]:
    """根据 filename / mime_type 选择 parser。

    返回 (parser, resolved_mime_type)。

    优先级：
    1. 显式传入的 mime_type
       ↓ (未命中)
    2. 文件扩展名 (.pdf/.md/.txt)
       ↓ (未命中)
    3. mimetypes 库推断
       ↓ (未命中)
    4. 兜底：text/plain 纯文本解析器

    """
    # 1. 优先按显式 MIME
    if mime_type:
        m = mime_type.lower().split(";")[0].strip()
        if m in _PARSERS_BY_MIME:
            return _PARSERS_BY_MIME[m], m

    # 2. 按文件扩展名
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _PARSERS_BY_EXT:
            parser = _PARSERS_BY_EXT[ext]
            resolved = mime_type or (
                parser.supported_mimes[0]
                if parser.supported_mimes
                else "application/octet-stream"
            )
            return parser, resolved

        # 3. mimetypes 推断
        guessed, _ = mimetypes.guess_type(filename)
        if guessed and guessed.lower() in _PARSERS_BY_MIME:
            return _PARSERS_BY_MIME[guessed.lower()], guessed.lower()

    # 4. 兜底：纯文本
    fallback = _PARSERS_BY_MIME.get("text/plain")
    if fallback is None:
        raise ParseError(
            f"无可用 parser（filename={filename}, mime={mime_type}），"
            "且未注册 text/plain 兜底。"
        )
    return fallback, "text/plain"


def list_supported_mimes() -> list[str]:
    """供前端展示「支持哪些格式」。"""
    return sorted(_PARSERS_BY_MIME.keys())
