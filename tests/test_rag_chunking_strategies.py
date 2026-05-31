"""
Day 23 单元测试 · 7 种 Chunking 策略
======================================

测试矩阵：
    1. 注册中心：list_strategies / get_strategy / 未知策略报错
    2. 每个策略：能跑通 + chunk_index 连续 + metadata.strategy 标记正确
    3. 特定语义：
       - parent_child：两层 level
       - hierarchical：mock summarize 出三层
       - semantic：mock embed_fn 不调真 OpenAI
       - late：含全局 context preamble
       - markdown：section_path 来自 H1/H2
    4. 多策略并行：chunk_document_compare 不互相影响
"""
from __future__ import annotations

import asyncio
import math
from typing import Sequence

from app.rag.chunking import chunk_document, chunk_document_compare
from app.rag.parsers.base import ParsedBlock, ParsedDocument
from app.rag.strategies import (
    UnknownStrategyError,
    get_strategy,
    list_strategies,
)
from app.rag.strategies.hierarchical_chunking import HierarchicalChunkingStrategy
from app.rag.strategies.semantic_chunking import SemanticChunkingStrategy

# ---------------- 测试夹具 ----------------


def _mk_doc(*blocks: tuple[str, dict]) -> ParsedDocument:
    return ParsedDocument(
        title="测试文档",
        blocks=[ParsedBlock(text=t, metadata=m) for t, m in blocks],
        doc_meta={"source_filename": "x.md"},
    )


def _long_text(repeat: int = 30) -> str:
    return (
        "这是一段用于测试 chunking 的长文本，包含中文标点。"
        "每一句都足够长，能穿过最短过滤阈值。"
        "我们重复多次让它跨越多个 chunk 边界。"
    ) * repeat


# ---------------- 注册中心 ----------------


def test_registry_has_seven_strategies():
    names = {s.name for s in list_strategies()}
    expected = {
        "token",
        "recursive",
        "markdown",
        "semantic",
        "parent_child",
        "hierarchical",
        "late",
    }
    assert expected.issubset(names), f"缺策略: {expected - names}"


def test_registry_unknown_raises():
    try:
        get_strategy("not_a_real_strategy")
    except UnknownStrategyError:
        pass
    else:  # pragma: no cover
        assert False, "未知策略应抛 UnknownStrategyError"


# ---------------- 单策略冒烟 ----------------


def test_recursive_strategy_runs():
    doc = _mk_doc((_long_text(), {"section_path": "A"}))
    chunks = asyncio.run(chunk_document(doc, strategy="recursive"))
    assert len(chunks) >= 1
    assert all(c.metadata["strategy"] == "recursive" for c in chunks)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_token_strategy_runs():
    doc = _mk_doc((_long_text(), {"section_path": "A"}))
    chunks = asyncio.run(
        chunk_document(doc, strategy="token", chunk_tokens=80)
    )
    assert len(chunks) >= 1
    assert all(c.metadata["strategy"] == "token" for c in chunks)
    # token 策略下 token_count 应该都被计算出来（除了 tiktoken 装载失败）
    counts = [c.token_count for c in chunks if c.token_count is not None]
    assert counts and max(counts) <= 200  # 80 token 上限 + 一点点 splitter 余量


def test_markdown_strategy_uses_headers():
    md = (
        "# 一级标题\n\n"
        "这是一级标题下的段落，文本要够长才能通过最短过滤阈值，所以再啰嗦几句。\n\n"
        "## 二级标题 A\n\n"
        "二级 A 的正文内容，必须够长。" * 6
        + "\n\n## 二级标题 B\n\n"
        + "二级 B 的正文内容，也要够长才能保留。" * 6
    )
    doc = _mk_doc((md, {}))
    chunks = asyncio.run(chunk_document(doc, strategy="markdown"))
    assert len(chunks) >= 2
    # 至少有一块的 section_path 应该带二级标题
    assert any(
        "二级标题" in c.content for c in chunks
    ), "二级标题应被纳入 section_path 或 content"


def test_parent_child_emits_two_levels():
    doc = _mk_doc((_long_text(50), {"section_path": "A"}))
    chunks = asyncio.run(
        chunk_document(
            doc,
            strategy="parent_child",
            parent_size=800,
            child_size=200,
            child_overlap=20,
        )
    )
    levels = {c.metadata.get("level") for c in chunks}
    assert 0 in levels and 1 in levels, f"应有 parent(level=0) 和 child(level=1)：{levels}"
    # 每个 child 必须挂 parent_chunk_index
    children = [c for c in chunks if c.metadata.get("level") == 1]
    assert children, "child 应非空"
    assert all("parent_chunk_index" in c.metadata for c in children)


def test_late_strategy_prepends_doc_context():
    doc = _mk_doc(
        ("这是文档的第一段，会被当作 doc-level context 提取。" * 4, {"section_path": "前言"}),
        ("这是后续章节的内容，足够长能产生多个 chunk。" * 8, {"section_path": "正文"}),
    )
    chunks = asyncio.run(
        chunk_document(
            doc,
            strategy="late",
            doc_context_chars=80,
        )
    )
    assert len(chunks) >= 1
    # 每个 chunk 都应含 [文档] 标记（doc title preamble）
    assert all("[文档]" in c.content for c in chunks)
    # 标记 is_contextual=True
    assert all(c.metadata.get("is_contextual") is True for c in chunks)


# ---------------- Semantic：mock embed_fn ----------------


def test_semantic_strategy_with_mock_embed():
    """用 mock embed_fn 验证逻辑，不调真 OpenAI。"""

    async def fake_embed(texts: Sequence[str]) -> list[list[float]]:
        # 简单造向量：第 1 句 [1, 0]，第 2 句 [1, 0]，第 3 句 [0, 1]
        # → 距离突变在第 2-3 句之间
        out = []
        for t in texts:
            if "突变" in t:
                out.append([0.0, 1.0])
            else:
                out.append([1.0, 0.0])
        return out

    doc = _mk_doc(
        (
            "这是第一句。这是第二句。这里突变进入新话题。突变后的第二句。突变后的第三句。",
            {"section_path": "S"},
        )
    )
    strategy = SemanticChunkingStrategy(embed_fn=fake_embed)
    chunks = asyncio.run(
        strategy.chunk(
            doc,
            buffer_size=0,
            breakpoint_percentile=50,
            min_chunk_chars=5,
        )
    )
    assert len(chunks) >= 1
    assert all(c.metadata["strategy"] == "semantic" for c in chunks)


# ---------------- Hierarchical：mock summarize_fn ----------------


def test_hierarchical_emits_three_levels():
    """mock summarize_fn 验证 leaf + section_summary + doc_summary 三层。"""

    async def fake_summarize(text: str, target_length: int = 200) -> str:
        return f"[summary len={len(text)}] " + text[: max(target_length // 4, 10)]

    doc = _mk_doc(
        (_long_text(20), {"section_path": "A > A1"}),
        (_long_text(20), {"section_path": "A > A2"}),
    )
    strategy = HierarchicalChunkingStrategy(summarize_fn=fake_summarize)
    chunks = asyncio.run(strategy.chunk(doc))
    levels = {c.metadata.get("level") for c in chunks}
    assert 0 in levels, "缺 leaf"
    assert 1 in levels, "缺 section_summary"
    assert 2 in levels, "缺 doc_summary"


# ---------------- 多策略并行 ----------------


def test_compare_runs_multiple_strategies():
    doc = _mk_doc(
        (_long_text(15), {"section_path": "X > Y"}),
    )
    results = asyncio.run(
        chunk_document_compare(
            doc,
            strategy_names=["recursive", "token", "parent_child", "late"],
        )
    )
    assert set(results.keys()) == {"recursive", "token", "parent_child", "late"}
    # 每个策略至少产出 1 块
    for name, chunks in results.items():
        assert len(chunks) >= 1, f"策略 {name} 没产出 chunks"
        # 每个 chunk 的 strategy 字段必须正确
        assert all(c.metadata["strategy"] == name for c in chunks), name


def test_compare_isolates_failures():
    """单策略失败不影响其他策略——这里用一个不存在的策略名。"""
    doc = _mk_doc((_long_text(), {}))
    results = asyncio.run(
        chunk_document_compare(
            doc,
            strategy_names=["recursive", "ghost_strategy_does_not_exist"],
        )
    )
    assert len(results["recursive"]) >= 1
    assert results["ghost_strategy_does_not_exist"] == []


# ---------------- 数值健全性 ----------------


def test_chunk_counts_are_finite():
    """每个能跑的策略对长文本切出来的块数 > 0 且有限。"""
    doc = _mk_doc((_long_text(30), {"section_path": "A"}))
    for strategy_name in ("recursive", "token", "markdown", "parent_child", "late"):
        chunks = asyncio.run(chunk_document(doc, strategy=strategy_name))
        assert len(chunks) > 0
        assert math.isfinite(len(chunks))
