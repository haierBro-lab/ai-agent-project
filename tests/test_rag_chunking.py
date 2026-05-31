"""
Day 22 单元测试 · Chunking（兼容回归）
========================================

Day 23 重构：
    chunk_document() 从同步改为 async，测试改成 asyncio.run() 包装；
    断言不变——保证默认 recursive 策略行为与 Day 22 完全一致。
"""
from __future__ import annotations

import asyncio

from app.rag.chunking import chunk_document
from app.rag.parsers.base import ParsedBlock, ParsedDocument


def _mk_doc(*blocks: tuple[str, dict]) -> ParsedDocument:
    return ParsedDocument(
        title="t",
        blocks=[ParsedBlock(text=t, metadata=m) for t, m in blocks],
        doc_meta={"source_filename": "x.md"},
    )


def test_chunk_index_continuous():
    long = "段落正文" * 200  # ~ 1200 字
    doc = _mk_doc((long, {"section_path": "A > A1"}))
    chunks = asyncio.run(
        chunk_document(doc, chunk_size=200, chunk_overlap=20)
    )
    assert len(chunks) > 1
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_section_path_in_content():
    doc = _mk_doc(
        (
            "一段足够长的段落用来测试 section path 是否会拼到 content 头部，文本要够长",
            {"section_path": "顶层 > 章节"},
        ),
    )
    chunks = asyncio.run(chunk_document(doc, chunk_size=500))
    assert len(chunks) >= 1
    assert "顶层 > 章节" in chunks[0].content


def test_short_blocks_filtered():
    doc = _mk_doc(
        ("短文本", {}),
        (
            "这是足够长的段落，超过二十字符，会被保留下来作为 chunk 的一部分",
            {},
        ),
    )
    chunks = asyncio.run(chunk_document(doc))
    assert len(chunks) == 1


def test_hash_is_stable():
    doc = _mk_doc(
        (
            "固定内容用来验证 hash 稳定性，这段文字必须够长才能通过最小长度过滤",
            {},
        )
    )
    a = asyncio.run(chunk_document(doc))
    b = asyncio.run(chunk_document(doc))
    assert [c.content_hash for c in a] == [c.content_hash for c in b]


def test_default_strategy_is_recursive():
    doc = _mk_doc(
        (
            "默认策略行为校验，文本足够长以通过最短过滤阈值，不要太短也不要太杂",
            {"section_path": "X"},
        )
    )
    chunks = asyncio.run(chunk_document(doc))
    assert len(chunks) >= 1
    assert all(c.metadata.get("strategy") == "recursive" for c in chunks)
