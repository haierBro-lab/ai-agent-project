"""
Query 变换器抽象基类（Day 25）
==============================

5 种 Query 变换的统一接口：
    Rewrite     : LLM 改写（澄清意图）
    HyDE        : 生成假设文档再 embed（Hypothetical Document Embedding）
    MultiQuery  : 一 query → N 变体并发（召回率 +）
    StepBack    : 先抽象原则再检索（复杂问题效果好）
    SelfQuery   : LLM 解析 query 抽取元数据过滤条件

设计：每个变换器接收原始 query，返回 `TransformResult`：
    - queries      : 变换后用于检索的 query 列表（HyDE/MultiQuery 多条，其余 1 条）
    - filter_hints : SelfQuery 提取的元数据过滤建议（供上层更新 MetadataFilter）
    - reasoning    : LLM 推理过程（调试 + Langfuse trace 用）
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TransformResult:
    """Query 变换结果。

    Attributes:
        queries      : 用于检索的 query 列表（通常 1 条，MultiQuery 多条）
        filter_hints : SelfQuery 解析出的元数据过滤建议
                       格式：{"strategy": "recursive", "document_ids": [1,2]} 等
        reasoning    : 变换过程中 LLM 的推理文本（调试用）
        transform    : 变换器名称
    """

    queries: list[str]
    filter_hints: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    transform: str = ""


class BaseQueryTransformer(ABC):
    """所有 Query 变换器的抽象基类。"""

    name: str = ""
    label: str = ""

    @abstractmethod
    async def transform(self, query: str) -> TransformResult:
        """把原始 query 变换为一个或多个检索 query。

        Args:
            query : 用户原始 query
        Returns:
            TransformResult（queries 非空，filter_hints 可选）
        """

    async def transform_batch(self, queries: list[str]) -> list[TransformResult]:
        """批量变换（默认顺序执行；子类可覆盖并发）。"""
        results = []
        for q in queries:
            results.append(await self.transform(q))
        return results
