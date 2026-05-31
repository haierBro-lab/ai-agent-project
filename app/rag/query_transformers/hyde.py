"""
HyDE：Hypothetical Document Embedding（Day 25）
================================================

论文：Gao et al. "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022)

核心思路：
    1. 让 LLM 根据 query「虚构」一段可能包含答案的文档片段
    2. 对虚构文档 embed（而不是对原始 query embed）
    3. 用虚构文档的 embedding 做向量检索

直觉：
    用户 query「HNSW 的 ef_search 参数怎么调？」→ embedding 是「问题」向量
    HyDE 让 LLM 生成「ef_search 参数控制 HNSW 图遍历宽度，默认 40，
    增大可提升召回率……」→ embedding 是「答案」向量
    「答案」向量比「问题」向量更接近 DB 里存的文档，召回率更高。

何时用：
    - Query 和文档风格差异大（问题 vs 陈述句）
    - Zero-shot 场景（没有检索微调数据）

代价：
    额外 1 次 LLM 生成（~300ms，tokens 略多）
"""
from __future__ import annotations

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult

_HYDE_PROMPT = """\
请根据以下问题，生成一段可能包含答案的技术文档片段（150-200 字）。
不需要是完全正确的——重点是风格和语气接近真实技术文档。
直接输出文档内容，不要加标题、序号或解释。

问题：{query}"""


class HyDETransformer(BaseQueryTransformer):
    """Hypothetical Document Embedding 变换器。

    返回的 queries[0] 是「假设文档」字符串，用于替代原始 query 做 embedding 检索。
    """

    name = "hyde"
    label = "HyDE（假设文档 Embedding）"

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
                {"role": "user", "content": _HYDE_PROMPT.format(query=query)},
            ],
            temperature=0.7,   # 高温度让假设文档更多样
            max_tokens=300,
        )
        hypo_doc = resp.choices[0].message.content.strip()
        if not hypo_doc:
            hypo_doc = query  # 回退
        return TransformResult(
            queries=[hypo_doc],
            reasoning=f"hypothetical doc generated ({len(hypo_doc)} chars)",
            transform=self.name,
        )
