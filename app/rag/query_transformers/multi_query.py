"""
Multi-Query 变换器（Day 25）
==============================

一个 query → N 个语义变体并发检索 → 去重合并。

原理：
    同一个问题可以有多种表达方式，不同表达可能命中不同的 chunk。
    比如「怎么加速 pgvector 查询」可以变成：
        - "pgvector 向量检索性能优化"
        - "PostgreSQL 向量索引配置"
        - "HNSW 参数调优方法"
    三路并发检索后对结果 RRF 融合（或简单 union + 去重）。

代价：N 次 LLM 调用 + N 次检索；默认 N=3。
建议：在检索速度敏感的路径上慎用；复杂问题召回率显著提升。
"""
from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult

logger = logging.getLogger(__name__)

_MULTI_QUERY_PROMPT = """\
请将以下问题改写为 {n} 个不同角度的检索 query（语义相近但用词不同）。
返回 JSON 数组格式，不要有其他文字，例如：
["query1", "query2", "query3"]

原始问题：{query}"""


class MultiQueryTransformer(BaseQueryTransformer):
    """多 Query 变体生成器。

    返回的 queries 包含 n 个变体（包含原始 query）。
    调用方负责并发检索 + 去重合并。
    """

    name = "multi_query"
    label = "Multi-Query（多变体并发）"

    def __init__(self, n: int = 3, model: str = "gpt-4o-mini") -> None:
        """
        Args:
            n     : 生成的 query 变体数量
            model : LLM 模型名
        """
        self.n = n
        self._model = model
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def transform(self, query: str) -> TransformResult:
        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": _MULTI_QUERY_PROMPT.format(n=self.n, query=query),
                }
            ],
            temperature=0.5,
            max_tokens=400,
        )
        raw = resp.choices[0].message.content.strip()

        # 解析 JSON；失败时回退到原始 query
        try:
            variants: list[str] = json.loads(raw)
            if not isinstance(variants, list):
                raise ValueError("不是列表")
            variants = [str(v).strip() for v in variants if str(v).strip()]
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("[multi_query] JSON 解析失败 %s，回退到原始 query", e)
            variants = [query]

        # 确保原始 query 也在列表里（不重复添加）
        if query not in variants:
            variants = [query] + variants

        return TransformResult(
            queries=variants[: self.n + 1],  # 不超过 n+1 条（原始 + n 变体）
            reasoning=f"generated {len(variants)} variants",
            transform=self.name,
        )
