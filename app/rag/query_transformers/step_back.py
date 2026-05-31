"""
Step-Back Prompting 变换器（Day 25）
======================================

论文：Zheng et al. "Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models" (2023)

核心思路：
    对于「具体」的问题，先让 LLM 提炼出更「抽象」的原则/概念，
    然后用抽象 query 检索，最后结合抽象知识回答具体问题。

例子：
    具体 query：「PostgreSQL 16 里怎么给 vector 列加 HNSW 索引？」
    Step-Back query：「向量数据库的近似最近邻（ANN）索引原理」

    先检索「ANN 索引原理」相关内容，再检索「PostgreSQL HNSW 语法」，
    两路合并给 LLM 既有原理背景又有操作细节。

何时用：
    - 需要背景知识才能回答的专业问题
    - 「如何」类问题（需要先理解「为什么」）
    - 跨概念关联问题（涉及多个领域知识）
"""
from __future__ import annotations

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult

_STEP_BACK_PROMPT = """\
以下是一个具体的技术问题。请提炼出回答这个问题所需的更抽象、更基础的概念或原理，
形成一个「退一步」的检索 query。

具体问题：{query}

直接输出抽象 query，不要解释，不要引号。"""


class StepBackTransformer(BaseQueryTransformer):
    """Step-Back Prompting：先抽象再检索。

    返回的 queries 包含两条：
        queries[0] : 原始 query（具体细节）
        queries[1] : Step-Back query（抽象原则）
    调用方并发检索两条，合并后一起喂给 LLM。
    """

    name = "step_back"
    label = "Step-Back（抽象原则检索）"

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
                {"role": "user", "content": _STEP_BACK_PROMPT.format(query=query)},
            ],
            temperature=0.3,
            max_tokens=150,
        )
        abstract_query = resp.choices[0].message.content.strip()
        if not abstract_query:
            abstract_query = query

        return TransformResult(
            # 两条：原始（具体）+ 抽象（原则）
            queries=[query, abstract_query],
            reasoning=f"step-back: {abstract_query!r}",
            transform=self.name,
        )
