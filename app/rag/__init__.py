"""
生产级 RAG 模块（Phase 2 · Day 22 起）
======================================

模块边界：
    parsers/        多格式解析（PDF / DOCX / Markdown / HTML / 代码）
    chunking.py     切块策略（Day 23 重构成 6 种策略）
    embeddings.py   Embedding 服务（批量 + 重试 + 缓存）
    pipeline.py     异步 Ingestion 流水线（parse → chunk → embed → 入库）
    ingestion.py    Ingestion 入口 service
    retrieval.py    检索服务（Day 24 多路召回）
    rerank.py       Reranker（Day 26 Cross-Encoder）
    models.py       SQLAlchemy ORM（4 张 RAG 表）
    schemas.py      Pydantic 请求/响应模型

设计原则：
    1. 不重造轮子：能用 langchain-text-splitters / pgvector 就直接用
    2. 不做孤岛：和现有 ai-agent-project 共享 DB / Langfuse / 配置
    3. 可灰度：通过 RAG_MODE=legacy|v2 切换，老 markdown 检索作 fallback
    4. 可观测：每一阶段（parse/chunk/embed）都落 ingestion_jobs + DLQ

参考实现：
    Java 版 D:/ai_project2/rag-doc-qa（Spring AI + Milvus）
"""
from app.rag.models import (  # noqa: F401
    RagDocument,
    RagChunk,
    RagIngestionJob,
    RagIngestionDLQ,
    DocumentStatus,
    IngestionStage,
)
