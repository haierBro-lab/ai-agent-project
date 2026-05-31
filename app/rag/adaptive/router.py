"""
Adaptive Router：Query 复杂度路由（Day 29）
============================================

根据 query 的复杂度，自动路由到不同的 RAG pipeline：

    simple  → Direct RAG（直接向量检索 → 生成）
    medium  → Hybrid RAG（Dense + BM25 + RRF + Rerank）
    complex → Self-RAG 或 CRAG（自反思 + 降级）
    global  → GraphRAG（Community Summary）

复杂度判断逻辑（启发式 + LLM 混合）：
    1. Query 长度 < 20 字：simple
    2. 含有「为什么/原理/对比/区别」关键词：complex
    3. 含有「什么/怎么/如何」：medium
    4. LLM 分类（当启发式规则无法确定时）
"""
from __future__ import annotations

import re
from enum import Enum


class QueryComplexity(str, Enum):
    simple = "simple"
    medium = "medium"
    complex = "complex"
    global_summary = "global"


# 关键词规则（启发式，快速判断）
_COMPLEX_PATTERNS = re.compile(
    r"(为什么|原理|区别|对比|比较|优缺点|why|compare|difference|principle)",
    re.IGNORECASE,
)
_GLOBAL_PATTERNS = re.compile(
    r"(总结|概述|整体|全部|所有|overview|summary|everything)",
    re.IGNORECASE,
)
_SIMPLE_PATTERNS = re.compile(
    r"^.{0,25}$"  # 短 query
)


class AdaptiveRouter:
    """Query 复杂度路由器。

    classify_query：轻量启发式规则，< 1ms
    classify_with_llm：精准但慢（~200ms），默认不用
    """

    def classify_query(self, query: str) -> QueryComplexity:
        """启发式规则分类（同步，无 LLM 调用）。"""
        query = query.strip()

        if _GLOBAL_PATTERNS.search(query):
            return QueryComplexity.global_summary

        if _COMPLEX_PATTERNS.search(query):
            return QueryComplexity.complex

        if len(query) < 20:
            return QueryComplexity.simple

        return QueryComplexity.medium

    async def classify_with_llm(self, query: str) -> QueryComplexity:
        """LLM 精准分类（复杂场景下调用）。"""
        from openai import AsyncOpenAI
        from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
        import json

        client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"对以下 query 的复杂度分类，只返回一个词：simple/medium/complex/global\n"
                        f"简单问题（直接事实查询）→ simple\n"
                        f"中等（需要多步骤信息）→ medium\n"
                        f"复杂（需要推理/对比/原理解析）→ complex\n"
                        f"全局（总结整体/所有内容）→ global\n\n"
                        f"Query：{query}"
                    ),
                }
            ],
            temperature=0,
            max_tokens=10,
        )
        raw = resp.choices[0].message.content.strip().lower()
        try:
            return QueryComplexity(raw)
        except ValueError:
            return QueryComplexity.medium  # 无法识别时默认 medium

    async def route(
        self,
        query: str,
        *,
        top_k: int = 10,
        use_llm_classify: bool = False,
    ) -> list:
        """根据 query 复杂度路由到合适的 pipeline 并执行检索。

        Returns:
            RetrievedChunk 列表（统一接口）
        """
        from app.rag.retrievers.base import MetadataFilter

        if use_llm_classify:
            complexity = await self.classify_with_llm(query)
        else:
            complexity = self.classify_query(query)

        filters = MetadataFilter()

        if complexity == QueryComplexity.simple:
            from app.rag.retrievers.dense import DenseRetriever
            return await DenseRetriever().retrieve(query, top_k=top_k, filters=filters)

        elif complexity == QueryComplexity.medium:
            from app.rag.retrievers import HybridRetriever
            return await HybridRetriever().retrieve(query, top_k=top_k, filters=filters)

        elif complexity == QueryComplexity.complex:
            from app.rag.adaptive.self_rag import SelfRAGPipeline
            return await SelfRAGPipeline().retrieve(query, top_k=top_k)

        elif complexity == QueryComplexity.global_summary:
            from app.rag.graph.graph_retriever import GraphRetriever
            return await GraphRetriever().retrieve(query, top_k=top_k)

        return []
