"""
Chunking 调度入口（Day 23 重构）
==================================

Day 22：单一 Recursive 策略，同步 `chunk_document()`。
Day 23：策略模式重构——所有策略实现在 `app/rag/strategies/`，
        本文件只做派发 + 向后兼容（pipeline.py 历史 import 不破坏）。

向后兼容性：
    - `Chunk` 类从 `strategies.base` re-export，旧 import 路径仍然可用
    - `chunk_document(parsed)` 默认走 `recursive` 策略，行为与 Day 22 一致
    - 函数签名从同步改为 async（调用点 pipeline.py 加 await 即可）

新增能力：
    - `chunk_document(parsed, strategy="semantic", ...)` 切换策略
    - `chunk_document_compare(parsed, strategy_names=[...])` 多策略并行预览
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.rag.parsers.base import ParsedDocument

# re-export 给 pipeline.py 等老调用方
from app.rag.strategies.base import (  # noqa: F401
    Chunk,
    StrategyInfo,
    UnknownStrategyError,
)

logger = logging.getLogger(__name__)


async def chunk_document(
    parsed: ParsedDocument,
    *,
    strategy: str = "recursive",
    **opts: Any,
) -> list[Chunk]:
    """把 ParsedDocument 切成 Chunk 列表（按策略名派发）。

    Args:
        parsed: parser 阶段的输出
        strategy: 策略名，默认 "recursive"
        **opts: 透传给具体策略的参数（chunk_size / chunk_overlap / ...）

    Raises:
        UnknownStrategyError: 策略名未注册

    Note:
        默认参数（chunk_size 等）和 Day 22 行为对齐，pipeline.py 不传任何
        额外参数也能照常工作。
    """
    # 延迟 import 避免循环：strategies/__init__ 要读 base.py 而不是反过来
    from app.rag.strategies import get_strategy

    strategy_obj = get_strategy(strategy)
    logger.info(
        "[chunking] strategy=%s blocks=%d opts=%s",
        strategy,
        len(parsed.blocks),
        {k: v for k, v in opts.items() if k != "embed_fn" and k != "summarize_fn"},
    )
    return await strategy_obj.chunk(parsed, **opts)


async def chunk_document_compare(
    parsed: ParsedDocument,
    *,
    strategy_names: list[str] | None = None,
    options_per_strategy: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[Chunk]]:
    """同一文档同时跑多策略，返回 `{strategy_name: chunks}`。

    用于 `/api/rag/chunking/preview` 接口，前端可视化对比。
    并发跑——semantic 等慢策略不会阻塞其他策略。

    Args:
        strategy_names: 想跑的策略列表；None 时跑全部已注册策略
        options_per_strategy: 各策略独立参数；未提供的用策略 default_options
    """
    from app.rag.strategies import get_strategy, list_strategies

    if strategy_names is None:
        strategy_names = [s.name for s in list_strategies()]

    options_per_strategy = options_per_strategy or {}

    async def _run(name: str) -> tuple[str, list[Chunk] | Exception]:
        try:
            strat = get_strategy(name)
            opts = options_per_strategy.get(name, {})
            chunks = await strat.chunk(parsed, **opts)
            return name, chunks
        except Exception as e:  # noqa: BLE001
            logger.exception("[chunking compare] %s 失败", name)
            return name, e

    pairs = await asyncio.gather(*(_run(n) for n in strategy_names))

    out: dict[str, list[Chunk]] = {}
    for name, result in pairs:
        if isinstance(result, Exception):
            logger.warning("[chunking compare] %s 失败：%s", name, result)
            out[name] = []
        else:
            out[name] = result
    return out
