"""
RAG 模块 Pydantic 请求/响应模型（Day 22）
==========================================
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ---------------- 文档 ----------------


class DocumentSummary(BaseModel):
    id: int
    source_uri: str
    title: str | None = None
    mime_type: str
    size_bytes: int
    version: int
    status: str
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentDetail(DocumentSummary):
    content_hash: str
    meta: dict[str, Any] = Field(default_factory=dict)
    owner_id: str | None = None
    error: str | None = None


class DocumentList(BaseModel):
    items: list[DocumentSummary]
    total: int
    page: int
    size: int


# ---------------- 上传 ----------------


class DocumentUploadResponse(BaseModel):
    document_id: int
    job_id: int
    status: str
    message: str


# ---------------- Chunk ----------------


class ChunkSummary(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    token_count: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


# ---------------- Job ----------------


class IngestionJobInfo(BaseModel):
    id: int
    document_id: int
    stage: str
    progress: int
    total_chunks: int | None = None
    processed_chunks: int
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


# ---------------- Day 23：Chunking 策略对比 ----------------


class ChunkingStrategyInfo(BaseModel):
    """单个策略的元信息（GET /api/rag/chunking/strategies 返回）。"""

    name: str
    label: str
    description: str
    default_options: dict[str, Any] = Field(default_factory=dict)


class ChunkingPreviewRequest(BaseModel):
    """POST /api/rag/chunking/preview 请求体。

    text 与 document_id 二选一：
        - 提供 text：直接对纯文本切块
        - 提供 document_id：拉已上传文档（不解析图片，仅用 chunks 表
          回放最近一版 raw blocks 不可行——所以此接口要求重新提供 raw_text，
          或者 Day 33 前端会先把 parser 还原结果发过来）
    """

    text: str | None = Field(
        default=None,
        description="待切块的原始文本（可携带 markdown 标题）",
        max_length=200_000,
    )
    document_id: int | None = Field(
        default=None,
        description="基于已上传文档（取该文档最近一次 parse 结果）",
    )
    strategies: list[str] = Field(
        default_factory=list,
        description="想跑的策略名列表；为空则跑全部已注册策略",
    )
    options_per_strategy: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="各策略的覆盖参数；未提供的用策略 default_options",
    )


class ChunkPreviewItem(BaseModel):
    """preview 返回的单块。"""

    chunk_index: int
    content: str
    content_hash: str
    token_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StrategyPreviewResult(BaseModel):
    """单个策略的预览结果（含统计）。"""

    strategy: str
    chunks: list[ChunkPreviewItem]
    chunk_count: int
    total_chars: int
    avg_chars: float
    min_chars: int
    max_chars: int
    avg_tokens: float | None = None
    error: str | None = None


class ChunkingPreviewResponse(BaseModel):
    """POST /api/rag/chunking/preview 返回。"""

    source: str  # "text" 或 "document"
    document_id: int | None = None
    text_length: int
    results: list[StrategyPreviewResult]


# ---------------- Day 24：多路召回搜索 ----------------


class SearchRequest(BaseModel):
    """POST /api/rag/search 请求体。

    mode 控制召回路径：
        dense   - 仅 pgvector 向量检索
        bm25    - 仅 BM25 全文检索
        hybrid  - Dense + BM25 + RRF 融合（默认，推荐）
    """

    query: str = Field(..., min_length=1, max_length=2000, description="检索 query")
    mode: str = Field(
        default="hybrid",
        pattern="^(dense|bm25|hybrid)$",
        description="召回模式",
    )
    top_k: int = Field(default=10, ge=1, le=50)
    # 元数据过滤
    level: int | None = Field(default=0, description="chunk 层级（0=leaf）")
    strategy: str | None = Field(default=None, description="限定 chunking 策略")
    document_ids: list[int] | None = Field(default=None, description="限定文档范围")
    # 高级选项
    expand_parent: bool = Field(default=True, description="是否展开 Parent-Child")
    rrf_k: int = Field(default=60, ge=1, le=1000, description="RRF 融合参数 k")


class SearchResultItem(BaseModel):
    """单条检索结果。"""

    chunk_id: int
    document_id: int
    content: str
    score: float
    retriever: str
    rank: int
    meta: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """POST /api/rag/search 返回。"""

    query: str
    mode: str
    total: int
    results: list[SearchResultItem]
    elapsed_ms: float


# ---------------- Day 25：Query 变换 ----------------


class QueryTransformRequest(BaseModel):
    """POST /api/rag/query-transform 请求体。"""

    query: str = Field(..., min_length=1, max_length=2000)
    transform: str = Field(
        default="rewrite",
        description="变换器名：rewrite / hyde / multi_query / step_back / self_query",
    )
    # multi_query 专用参数
    n_variants: int = Field(default=3, ge=1, le=10)


class QueryTransformResponse(BaseModel):
    """POST /api/rag/query-transform 返回。"""

    original_query: str
    transform: str
    queries: list[str]
    filter_hints: dict[str, Any] = Field(default_factory=dict)
    reasoning: str
    elapsed_ms: float


# ---------------- Day 26：Reranker ----------------


class RerankRequest(BaseModel):
    """POST /api/rag/rerank 请求体。"""

    query: str = Field(..., min_length=1, max_length=2000)
    # 候选 chunk_ids（先通过 /search 拿到，再传 chunk_ids 做精排）
    chunk_ids: list[int] = Field(..., min_length=1, max_length=100)
    top_k: int = Field(default=5, ge=1, le=50)


class RankedResultItem(BaseModel):
    chunk_id: int
    document_id: int
    content: str
    score: float          # 原始召回分数
    rerank_score: float   # 精排分数 [0, 1]
    rank: int
    retriever: str
    meta: dict[str, Any] = Field(default_factory=dict)


class RerankResponse(BaseModel):
    query: str
    reranker: str
    total: int
    results: list[RankedResultItem]
    elapsed_ms: float


# ---------------- Day 30：Generation ----------------


class GenerateRequest(BaseModel):
    """POST /api/rag/generate 请求体。"""

    query: str = Field(..., min_length=1, max_length=2000)
    # 可选：直接传 chunk_ids（已有精排结果）；不传则走 HybridRetriever 自动召回
    chunk_ids: list[int] | None = Field(
        default=None,
        description="上游精排后的 chunk_ids（不传则自动检索）",
    )
    top_k: int = Field(default=6, ge=1, le=50)
    max_context_tokens: int = Field(default=4000, ge=500, le=16000)
    use_llm_compression: bool = False
    check_faithfulness: bool = False
    model: str = Field(default="gpt-4o-mini")


class CitedChunkItem(BaseModel):
    """引用来源摘要。"""

    ref_number: int
    chunk_id: int
    snippet: str
    source_url: str = ""
    document_id: int = -1


class FaithfulnessInfo(BaseModel):
    """幻觉检测结果（可为 None）。"""

    score: float
    supported_count: int
    unsupported_count: int
    is_faithful: bool
    unsupported_sentences: list[str] = Field(default_factory=list)


class GenerateResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitedChunkItem]
    faithfulness: FaithfulnessInfo | None = None
    compressed_token_count: int
    original_chunk_count: int
    compressed_chunk_count: int
    model: str
    elapsed_ms: float
