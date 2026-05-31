"""
Query 变换器子模块（Day 25）
=============================

5 种变换器按需 import：
    rewrite     : LLM 改写（去口语化）
    hyde        : Hypothetical Document Embedding
    multi_query : 一 query → N 变体并发
    step_back   : 先抽象原则再检索
    self_query  : LLM 解析 query 提取元数据过滤条件
"""
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult
from app.rag.query_transformers.rewrite import QueryRewriteTransformer
from app.rag.query_transformers.hyde import HyDETransformer
from app.rag.query_transformers.multi_query import MultiQueryTransformer
from app.rag.query_transformers.step_back import StepBackTransformer
from app.rag.query_transformers.self_query import SelfQueryTransformer

# 注册表：name → transformer（按需懒加载，不在 import 时建 LLM 客户端）
_TRANSFORMERS: dict[str, BaseQueryTransformer] = {
    "rewrite": QueryRewriteTransformer(),
    "hyde": HyDETransformer(),
    "multi_query": MultiQueryTransformer(),
    "step_back": StepBackTransformer(),
    "self_query": SelfQueryTransformer(),
}


def get_transformer(name: str) -> BaseQueryTransformer:
    if name not in _TRANSFORMERS:
        available = ", ".join(sorted(_TRANSFORMERS.keys()))
        raise KeyError(f"未知变换器：{name}。可用：{available}")
    return _TRANSFORMERS[name]


def list_transformers() -> list[str]:
    return sorted(_TRANSFORMERS.keys())


__all__ = [
    "BaseQueryTransformer",
    "TransformResult",
    "QueryRewriteTransformer",
    "HyDETransformer",
    "MultiQueryTransformer",
    "StepBackTransformer",
    "SelfQueryTransformer",
    "get_transformer",
    "list_transformers",
]
