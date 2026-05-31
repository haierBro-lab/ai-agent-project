"""
检索器抽象基类 + RetrievedChunk 数据结构（Day 24）
====================================================

设计要点：
    1. **BaseRetriever ABC**：与 Day 23 ChunkingStrategy 同款注册中心模式，
       新增检索策略 = 新增文件，不动派发逻辑。
    2. **RetrievedChunk**：检索结果统一载体，携带 score（相关性分数）
       和 retriever（来源，便于 RRF 融合 + 调试）。
    3. **MetadataFilter**：元数据过滤条件数据类，统一传递给所有 retriever。
       支持 level / strategy / owner_id / document_ids 维度过滤。

为什么不直接用 LangChain BaseRetriever？
    - 需要 async、携带 metadata filter、统一返回 score；
      LangChain BaseRetriever 的 get_relevant_documents 是同步且不传 filter；
    - 自实现接口薄，10 行，维护成本低于依赖一个大框架适配层。
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ============================================================
# 数据结构
# ============================================================


@dataclass
class RetrievedChunk:
    """检索器返回的单条结果。

    Attributes:
        chunk_id    : RagChunk.id（BigInteger，pgvector 主键）
        document_id : 所属文档 id
        content     : chunk 文本（已含 section_path preamble）
        score       : 相关性分数（越高越相关）；不同 retriever 分数量纲不同，
                      经 RRF 融合后统一到 [0, 1) 范围
        meta        : chunk 的 JSONB metadata（strategy / level / parent_chunk_index 等）
        retriever   : 来源 retriever 名（"dense" / "bm25" / "hybrid"）
        rank        : 本 retriever 内的排名（1-based，RRF 融合用）
    """

    chunk_id: int
    document_id: int
    content: str
    score: float
    meta: dict[str, Any] = field(default_factory=dict)
    retriever: str = ""
    rank: int = 0


@dataclass
class MetadataFilter:
    """元数据过滤条件（传给所有 retriever）。

    只取 level=0 的叶子 chunk（leaf chunk）是默认行为，因为：
        - level > 0 的是 summary chunk（Hierarchical 策略），不直接用于检索
        - Parent-Child 的 parent（level=0，但 chunk 较大）通过 parent_expand 回放

    Attributes:
        level         : 仅检索指定层级；None 表示不过滤（默认 0=leaf）
        strategy      : 限定 chunking 策略；None 表示不限
        owner_id      : 文档权限过滤（Day 32 完整实现，此处预留接口）
        document_ids  : 限定在哪些文档里检索；None 表示全库
        extra         : 其他自定义过滤（key → value 精确匹配）
    """

    level: int | None = 0              # 默认只取叶子 chunk
    strategy: str | None = None
    owner_id: str | None = None
    document_ids: list[int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ============================================================
# 抽象基类
# ============================================================


class BaseRetriever(ABC):
    """所有检索器的抽象基类。

    子类必须实现 `retrieve` 方法；同时设置类变量：
        name   : 注册中心 key（"dense" / "bm25" 等）
        label  : 前端展示名（"向量检索" / "BM25 全文" 等）
    """

    name: str = ""
    label: str = ""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """执行检索，返回 top_k 个带分数的结果（按 score 降序）。

        Args:
            query   : 用户原始 query（或 HyDE 变换后的 query）
            top_k   : 最多返回条数
            filters : 元数据过滤条件；None 使用默认（level=0）
        Returns:
            按 score 降序排列的 RetrievedChunk 列表；rank 字段由本方法填写
        """

    async def batch_retrieve(
        self,
        queries: list[str],
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[list[RetrievedChunk]]:
        """批量检索（默认并发跑，子类可覆盖以利用批处理 API）。"""
        return await asyncio.gather(
            *(self.retrieve(q, top_k=top_k, filters=filters) for q in queries)
        )


# ============================================================
# 注册中心
# ============================================================

_RETRIEVERS: dict[str, BaseRetriever] = {}


def register_retriever(retriever: BaseRetriever) -> None:
    """注册一个 retriever 实例（子模块 import 时自动调用）。"""
    if not retriever.name:
        raise ValueError(f"Retriever {type(retriever).__name__} 未设置 name")
    _RETRIEVERS[retriever.name] = retriever


def get_retriever(name: str) -> BaseRetriever:
    """按名称取 retriever；不存在抛 KeyError。"""
    if name not in _RETRIEVERS:
        available = ", ".join(sorted(_RETRIEVERS.keys())) or "(无)"
        raise KeyError(f"未知 retriever：{name}。已注册：{available}")
    return _RETRIEVERS[name]


def list_retrievers() -> list[str]:
    """返回所有已注册的 retriever 名称列表。"""
    return sorted(_RETRIEVERS.keys())
