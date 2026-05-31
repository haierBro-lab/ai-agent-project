"""
Chunking 策略子模块（Day 23）
==============================

7 种策略的统一注册入口。子模块 import 时自动注册到中心，
上层只通过 `get_strategy(name)` / `list_strategies()` 派发，
不直接 import 具体类——符合开闭原则。

策略清单：
    token         · Token-based（tiktoken 精确计数）
    recursive     · Recursive Character（Day 22 默认）
    markdown      · Markdown Header-aware（按 H1-H6 切块）
    semantic      · Semantic Chunking（embedding 余弦距离断点）
    parent_child  · Parent-Child（小块召回 / 大块给 LLM）
    hierarchical  · Hierarchical（leaf + section_summary + doc_summary）
    late          · Late Chunking（contextual prepending 工程版）

Day 24+ 检索阶段会读 chunk.metadata 里的 strategy/parent_id/level 字段
来执行不同的合并/扩展策略。
"""
from __future__ import annotations

# 关键：import 各模块触发 register_strategy
from app.rag.strategies import (  # noqa: F401
    hierarchical_chunking,
    late_chunking,
    markdown_chunking,
    parent_child_chunking,
    recursive_chunking,
    semantic_chunking,
    token_chunking,
)
from app.rag.strategies.base import (
    ChunkingStrategy,
    StrategyInfo,
    UnknownStrategyError,
    get_strategy,
    list_strategies,
    register_strategy,
)

__all__ = [
    "ChunkingStrategy",
    "StrategyInfo",
    "UnknownStrategyError",
    "get_strategy",
    "list_strategies",
    "register_strategy",
]
