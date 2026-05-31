"""
Query Rewrite 变换器（Day 25）
===============================

用 LLM 对原始 query 做改写：
    - 补全口语化/模糊的表达（"怎么搞这个" → "如何配置 pgvector HNSW 索引"）
    - 去掉冗余词（"请帮我查一下关于……的内容" → "……"）
    - 修正拼写错误

何时用：
    用户 query 非常口语化或模糊时，Rewrite 能显著提升 Dense 召回率。
    开销：1 次 LLM 调用（~200ms），轻量。
"""
from __future__ import annotations

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult

_REWRITE_PROMPT = """\
你是一个检索优化助手。请对以下用户的检索 query 进行改写，使其：
1. 意思更明确，去掉口语化表达
2. 去掉检索系统无用的客套词（"请帮我"、"查一下" 等）
3. 保留原始意图，不要添加不确定的假设

用户 query：{query}

直接输出改写后的 query，不要解释，不要引号。"""


class QueryRewriteTransformer(BaseQueryTransformer):
    """LLM Query 改写。"""

    name = "rewrite"
    label = "Query 改写"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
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
                {"role": "user", "content": _REWRITE_PROMPT.format(query=query)},
            ],
            temperature=0.2,
            max_tokens=200,
        )
        rewritten = resp.choices[0].message.content.strip()
        # 如果 LLM 返回空，回退原始 query
        if not rewritten:
            rewritten = query
        return TransformResult(
            queries=[rewritten],
            reasoning=f"original: {query!r} → rewritten: {rewritten!r}",
            transform=self.name,
        )
