"""
检索器子模块（Day 24）
======================

import 本模块会触发 dense / bm25 的自动注册（与 Day 23 strategies 同款机制）。
上层代码通过 `get_retriever("dense")` 取检索器，不直接 import 具体类。
"""
from app.rag.retrievers.base import (
    BaseRetriever,
    MetadataFilter,
    RetrievedChunk,
    get_retriever,
    list_retrievers,
    register_retriever,
)

# 触发自注册（import 副作用）
import app.rag.retrievers.dense  # noqa: F401
import app.rag.retrievers.bm25   # noqa: F401

# HybridRetriever 单独暴露（不注册到中心，用于搜索 API 直接实例化）
from app.rag.retrievers.hybrid import HybridRetriever, rrf_fuse, expand_to_parent  # noqa: F401

__all__ = [
    "BaseRetriever",
    "MetadataFilter",
    "RetrievedChunk",
    "HybridRetriever",
    "rrf_fuse",
    "expand_to_parent",
    "get_retriever",
    "list_retrievers",
    "register_retriever",
]
