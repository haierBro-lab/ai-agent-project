"""
Agentic RAG：LangGraph Agent 主动调用检索（Day 29）
=====================================================

与被动 RAG 的区别：
    被动 RAG：用户 query → 一次检索 → 生成答案
    Agentic RAG：LangGraph Agent 决定「何时检索」「检索什么」「检索几次」

核心思路：
    ReAct Agent（LangGraph StateGraph）有两个工具：
        1. rag_search(query)   : RAG 内部检索
        2. web_search(query)   : Web 检索（外部知识）
    Agent 自主决定调用顺序和次数。

何时用 Agentic RAG？
    - 问题需要多步骤检索（先找 A，再找与 A 相关的 B）
    - 不确定一次检索是否足够
    - 需要交叉验证（内部知识 + 外部知识对照）

本项目实现：
    简化版，集成 Day 12-16 已有的 LangGraph workflow
    （不重复造轮子，只展示接口集成层）
"""
from __future__ import annotations

import logging

from app.rag.retrievers.base import MetadataFilter, RetrievedChunk

logger = logging.getLogger(__name__)


class AgenticRAGPipeline:
    """Agentic RAG：封装 LangGraph ReAct Agent 为检索接口。

    底层使用 Day 12-16 的 researcher agent（已有 RAG + Web 搜索工具）。
    """

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        thread_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """通过 Agent 执行检索（Agent 自主决定检索策略）。

        Args:
            query     : 用户 query
            top_k     : 最终返回的 chunk 数量
            thread_id : LangGraph checkpoint thread_id（HITL 支持）

        Returns:
            Agent 检索到的 chunk 列表（可能来自内部 RAG + 外部 Web）
        """
        # 复用 Day 12 的 researcher agent
        try:
            from app.agents.researcher import ResearcherAgent
            from app.agents.state import AgentState

            state = AgentState(query=query, thread_id=thread_id or "agentic_rag")
            agent = ResearcherAgent()
            result_state = await agent.run(state)

            # 把 agent 的检索结果转换为 RetrievedChunk 格式
            raw_results = result_state.get("retrieved_chunks", [])
            chunks: list[RetrievedChunk] = []
            for i, item in enumerate(raw_results[:top_k]):
                chunks.append(
                    RetrievedChunk(
                        chunk_id=item.get("chunk_id", -i),
                        document_id=item.get("document_id", -1),
                        content=item.get("content", ""),
                        score=item.get("score", 0.5),
                        meta=item.get("meta", {}),
                        retriever="agentic",
                        rank=i + 1,
                    )
                )
            return chunks

        except ImportError:
            # Researcher agent 未导出 retrieved_chunks 时降级到 Hybrid
            logger.info("[agentic_rag] Researcher agent 接口不兼容，降级到 HybridRetriever")
            from app.rag.retrievers import HybridRetriever
            return await HybridRetriever().retrieve(
                query, top_k=top_k, filters=MetadataFilter()
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[agentic_rag] 失败 %s，降级到 Hybrid", e)
            from app.rag.retrievers import HybridRetriever
            return await HybridRetriever().retrieve(
                query, top_k=top_k, filters=MetadataFilter()
            )
