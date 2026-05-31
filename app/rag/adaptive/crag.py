"""
CRAG：Corrective RAG（Day 29）
=================================

论文：Yan et al. "Corrective Retrieval Augmented Generation" (2024)

核心思路：
    1. 先做内部检索（Dense/Hybrid）
    2. 评估检索结果的「置信度」（confidence）：
       - High confidence  → 直接使用
       - Low confidence   → Web 搜索兜底（外部知识库）
       - Ambiguous        → 内部 + 外部混合
    3. 返回「修正后」的上下文

本项目实现：
    内部检索 → LLM 评估置信度 → 低置信度时调 web_search MCP
    （Web 搜索已有 app/mcp/web_search.py，Day 14 实现）
"""
from __future__ import annotations

import logging

from app.rag.retrievers.base import MetadataFilter, RetrievedChunk

logger = logging.getLogger(__name__)

_CONFIDENCE_PROMPT = """\
以下是检索到的文档片段。请评估这些片段是否足以回答用户问题。
返回一个词：high（足够）/ low（不足）/ ambiguous（部分足够）

问题：{query}
检索结果摘要：{context_preview}"""


class CRAGPipeline:
    """Corrective RAG：检索置信度低时自动降级到 Web 搜索。"""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def _evaluate_confidence(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> str:
        """评估检索结果置信度。Returns: 'high' / 'low' / 'ambiguous'."""
        if not chunks:
            return "low"

        # 取前 3 个 chunk 摘要
        context_preview = "\n---\n".join(c.content[:300] for c in chunks[:3])
        try:
            resp = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": _CONFIDENCE_PROMPT.format(
                            query=query, context_preview=context_preview
                        ),
                    }
                ],
                temperature=0,
                max_tokens=10,
            )
            answer = resp.choices[0].message.content.strip().lower()
            if "high" in answer:
                return "high"
            elif "low" in answer:
                return "low"
            else:
                return "ambiguous"
        except Exception as e:  # noqa: BLE001
            logger.warning("[crag] 置信度评估失败 %s，默认 ambiguous", e)
            return "ambiguous"

    async def _web_search_chunks(self, query: str) -> list[RetrievedChunk]:
        """调 Web 搜索（复用 Day 14 的 web_search 工具）。"""
        try:
            from app.mcp.web_search import web_search

            results = await web_search(query, max_results=3)
            chunks: list[RetrievedChunk] = []
            for i, result in enumerate(results):
                content = f"{result.get('title', '')}\n{result.get('snippet', '')}"
                chunks.append(
                    RetrievedChunk(
                        chunk_id=-(i + 1),  # 负数 = 外部知识，非 DB chunk
                        document_id=-1,
                        content=content,
                        score=0.7,
                        meta={"source": "web", "url": result.get("url", "")},
                        retriever="web_search",
                        rank=i + 1,
                    )
                )
            return chunks
        except Exception as e:  # noqa: BLE001
            logger.warning("[crag] Web 搜索失败 %s，返回空", e)
            return []

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """CRAG 检索流程：内部 + 外部混合。"""
        from app.rag.retrievers import HybridRetriever

        # Step 1：内部检索
        internal = await HybridRetriever(expand_parent=False).retrieve(
            query, top_k=top_k, filters=MetadataFilter()
        )

        # Step 2：评估置信度
        confidence = await self._evaluate_confidence(query, internal)
        logger.debug("[crag] query=%r confidence=%s", query[:30], confidence)

        if confidence == "high":
            return internal[:top_k]

        if confidence == "low":
            # Step 3：Web 搜索兜底
            external = await self._web_search_chunks(query)
            return external or internal[:top_k]  # Web 搜索失败则回退内部

        # ambiguous：内部 + 外部混合
        external = await self._web_search_chunks(query)
        combined = internal[:top_k // 2] + external[:top_k // 2]
        return combined
