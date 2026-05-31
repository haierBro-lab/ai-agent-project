"""
ChunkingStrategy 抽象基类 + 注册中心（Day 23）
================================================

设计要点：
    1. **接口统一 async**：因为 Semantic/Hierarchical 要调 embedding/LLM；
       同步策略用 async def 包一层即可，开销可忽略。
    2. **注册中心模式**：与 parsers 同款——子模块 import 触发自注册，
       上层调用方只通过名称派发，不直接 import 具体策略类。
    3. **Chunk 与工具函数集中在 base**：避免 strategies 子模块和外层
       chunking.py 互相 import 形成循环。chunking.py 通过 re-export
       保留向后兼容（pipeline.py 已 import `Chunk`）。

为什么不直接复用 langchain 的 SemanticChunker？
    - 需要拉 langchain_experimental，依赖膨胀
    - 自己实现能 capture 全部 chunk metadata（chunk_index 连续编号、
      section_path 拼接），与 Day 22 已有约定一致
"""
from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from app.rag.parsers.base import ParsedDocument

logger = logging.getLogger(__name__)


# ---------------- 数据结构 ----------------


@dataclass
class Chunk:
    """切块结果（流水线内部数据结构，区别于 ORM 的 RagChunk）。

    特殊语义化字段（统一塞 metadata，不破坏 ORM 列）：
        strategy        : 来源策略名
        section_path    : 标题路径（H1 > H2 > H3）
        parent_index    : ParentChild / Hierarchical 用，指向父块的 chunk_index
        level           : Hierarchical 用，0=leaf / 1=section_summary / 2=doc_summary
        is_contextual   : Late Chunking 标记（embedding 前会再拼接 doc context）
    """

    chunk_index: int
    content: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    token_count: int | None = None


@dataclass(frozen=True)
class StrategyInfo:
    """策略元信息——给前端展示「有哪些策略 + 各自描述 + 默认参数」。"""

    name: str
    label: str
    description: str
    default_options: dict[str, Any]


class UnknownStrategyError(KeyError):
    """请求了一个未注册的策略名。"""


# ---------------- 工具函数（所有策略共用） ----------------


def count_tokens(text: str) -> int | None:
    """估算 token 数量（用于 metadata，非强制成功）。"""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # pragma: no cover
        return None


def compute_chunk_hash(content: str) -> str:
    """统一的 chunk content hash 算法（sha256 hex）。"""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_content_with_section(content: str, section_path: str | None) -> str:
    """把 section_path 拼到正文头部（embedding capture 主题用）。"""
    content = content.strip()
    if section_path:
        return f"{section_path}\n\n{content}"
    return content


def make_chunk(
    *,
    chunk_index: int,
    raw_content: str,
    section_path: str | None,
    base_metadata: dict[str, Any],
    strategy_name: str,
    extra_meta: dict[str, Any] | None = None,
    min_length: int = 20,
) -> Chunk | None:
    """创建一个 Chunk（统一的样板代码）。

    Returns:
        Chunk 或 None（content 长度小于 min_length 时过滤）。
    """
    raw = raw_content.strip()
    if len(raw) < min_length:
        return None

    content = build_content_with_section(raw, section_path)
    metadata: dict[str, Any] = {
        **base_metadata,
        "strategy": strategy_name,
    }
    if extra_meta:
        metadata.update(extra_meta)

    return Chunk(
        chunk_index=chunk_index,
        content=content,
        content_hash=compute_chunk_hash(content),
        metadata=metadata,
        token_count=count_tokens(content),
    )


# ---------------- 抽象基类 ----------------


class ChunkingStrategy(ABC):
    """所有 chunking 策略的抽象基类。

    子类必须设置：
        name             - 注册中心 key（小写下划线，全局唯一）
        label            - 前端展示中文短名
        description      - 一句话说明（tooltip）
        default_options  - 默认参数（前端预填表单）
    """

    name: ClassVar[str] = ""
    label: ClassVar[str] = ""
    description: ClassVar[str] = ""
    default_options: ClassVar[dict[str, Any]] = {}

    @abstractmethod
    async def chunk(
        self,
        parsed: ParsedDocument,
        **opts: Any,
    ) -> list[Chunk]:
        """把 ParsedDocument 切成 Chunk 列表。

        子类实现要点：
            - chunk_index 全局从 0 连续编号
            - section_path 应拼到 content 头部
            - 太短的 chunk 应过滤掉（用 make_chunk 自动处理）
            - 异常统一抛 RuntimeError，不要静默
        """

    def to_info(self) -> StrategyInfo:
        """导出元信息给 API 用。"""
        return StrategyInfo(
            name=self.name,
            label=self.label,
            description=self.description,
            default_options=dict(self.default_options),
        )


# ---------------- 注册中心 ----------------

_STRATEGIES: dict[str, ChunkingStrategy] = {}


def register_strategy(strategy: ChunkingStrategy) -> None:
    """注册一个策略实例到中心。

    各策略模块在 import 时调用本函数自注册。
    重复注册会覆盖（便于热替换 / 测试 mock）。
    """
    if not strategy.name:
        raise ValueError(f"策略 {type(strategy).__name__} 未设置 name")
    if strategy.name in _STRATEGIES:
        logger.warning("[chunking] 策略 %s 重复注册，将覆盖", strategy.name)
    _STRATEGIES[strategy.name] = strategy


def get_strategy(name: str) -> ChunkingStrategy:
    """按名称取策略，未注册抛 UnknownStrategyError。"""
    if name not in _STRATEGIES:
        available = ", ".join(sorted(_STRATEGIES.keys())) or "(无)"
        raise UnknownStrategyError(
            f"未知 chunking 策略：{name}。已注册：{available}"
        )
    return _STRATEGIES[name]


def list_strategies() -> list[StrategyInfo]:
    """列出所有已注册策略（按名称排序，便于前端稳定渲染）。"""
    return [
        s.to_info() for s in sorted(_STRATEGIES.values(), key=lambda x: x.name)
    ]
