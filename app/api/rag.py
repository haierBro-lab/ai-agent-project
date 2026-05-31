"""
RAG REST API（Day 22）
========================

接口清单：
    POST   /api/rag/documents            上传文档（multipart）
    GET    /api/rag/documents            分页列表
    GET    /api/rag/documents/{id}       详情
    DELETE /api/rag/documents/{id}       删除（级联删除 chunks）
    POST   /api/rag/documents/{id}/reindex  重新索引（重建 chunks + embedding）
    GET    /api/rag/documents/{id}/chunks   该文档的 chunks 分页
    GET    /api/rag/jobs/{id}            作业状态（轮询版；SSE Day 33 加）
    GET    /api/rag/supported-mimes      前端展示「支持哪些格式」

Day 22 不包含的接口（在后续 Day 加）：
    Day 24：POST /api/rag/search        多路召回检索
    Day 25：POST /api/rag/query-rewrite 查询变换
    Day 26：POST /api/rag/rerank        Reranker
    Day 33：SSE /api/rag/jobs/{id}/stream  实时进度
"""
from __future__ import annotations

import hashlib
import logging
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.rag.models import (
    DocumentStatus,
    RagChunk,
    RagDocument,
    RagIngestionJob,
)
from app.rag.parsers import detect_parser, list_supported_mimes
from app.rag.parsers.base import ParseError
from app.rag.pipeline import run_ingestion
from app.rag.schemas import (
    ChunkPreviewItem,
    ChunkSummary,
    ChunkingPreviewRequest,
    ChunkingPreviewResponse,
    ChunkingStrategyInfo,
    CitedChunkItem,
    DocumentDetail,
    DocumentList,
    DocumentSummary,
    DocumentUploadResponse,
    FaithfulnessInfo,
    GenerateRequest,
    GenerateResponse,
    IngestionJobInfo,
    QueryTransformRequest,
    QueryTransformResponse,
    RankedResultItem,
    RerankRequest,
    RerankResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    StrategyPreviewResult,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["RAG"])


# ---------------- 工具函数 ----------------


async def _doc_to_summary(
    doc: RagDocument, db: AsyncSession
) -> DocumentSummary:
    """文档摘要（含 chunk 数）。"""
    count = await db.scalar(
        select(func.count(RagChunk.id)).where(RagChunk.document_id == doc.id)
    )
    return DocumentSummary(
        id=doc.id,
        source_uri=doc.source_uri,
        title=doc.title,
        mime_type=doc.mime_type,
        size_bytes=doc.size_bytes,
        version=doc.version,
        status=doc.status,
        chunk_count=count or 0,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


# ---------------- 接口 ----------------


@router.get(
    "/supported-mimes",
    summary="支持的 MIME 类型",
    response_model=list[str],
)
async def supported_mimes() -> list[str]:
    return list_supported_mimes()


@router.post(
    "/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentUploadResponse,
    summary="上传文档（异步流水线）",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(description="待上传文件")],
    title: Annotated[str | None, Form()] = None,
    owner_id: Annotated[str | None, Form()] = None,
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """上传 → 落 source 元信息 → BackgroundTasks 异步处理流水线。

    幂等：相同 content_hash + version 不会重复创建。
    版本演进：相同 source_uri 不同内容 → version+1，老版本标 superseded。
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "文件为空")

    # parser 探测（不能解析的文件不收，避免占空间）
    try:
        _, mime = detect_parser(file.filename, file.content_type)
    except ParseError as e:
        raise HTTPException(415, f"不支持的格式：{e}")

    content_hash = hashlib.sha256(raw).hexdigest()
    source_uri = file.filename or f"upload-{content_hash[:12]}"

    # 1. 同 source_uri 已有版本？算下一个 version
    latest = await db.scalar(
        select(func.max(RagDocument.version)).where(
            RagDocument.source_uri == source_uri
        )
    )
    next_version = (latest or 0) + 1

    # 2. 完全相同 hash + version 已存在 → 幂等返回
    existing = await db.scalar(
        select(RagDocument).where(
            RagDocument.content_hash == content_hash,
            RagDocument.version == next_version,
        )
    )
    if existing:
        return DocumentUploadResponse(
            document_id=existing.id,
            job_id=existing.jobs[0].id if existing.jobs else 0,
            status=existing.status,
            message="完全相同的内容已存在（幂等）",
        )

    # 3. 老版本（同 source_uri）标 superseded
    if next_version > 1:
        from sqlalchemy import update

        await db.execute(
            update(RagDocument)
            .where(
                RagDocument.source_uri == source_uri,
                RagDocument.version < next_version,
                RagDocument.status == DocumentStatus.ready.value,
            )
            .values(status=DocumentStatus.superseded.value)
        )

    # 4. 写元信息
    doc = RagDocument(
        source_uri=source_uri,
        title=title or (file.filename.rsplit(".", 1)[0] if file.filename else None),
        mime_type=mime,
        size_bytes=len(raw),
        content_hash=content_hash,
        version=next_version,
        status=DocumentStatus.pending.value,
        owner_id=owner_id,
        meta={},
    )
    db.add(doc)
    await db.flush()

    # 5. 创建 job 占位（pipeline 内部还会建一条；这里先建是为了让前端立刻拿到 job_id）
    job = RagIngestionJob(document_id=doc.id)
    db.add(job)
    await db.flush()
    await db.commit()

    # 6. 后台异步跑流水线
    background_tasks.add_task(run_ingestion, doc.id, raw)

    return DocumentUploadResponse(
        document_id=doc.id,
        job_id=job.id,
        status=doc.status,
        message="已入队，流水线异步处理中",
    )


@router.get("/documents", response_model=DocumentList)
async def list_documents(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    status_filter: str | None = Query(None, alias="status"),
    db: AsyncSession = Depends(get_db),
) -> DocumentList:
    stmt = select(RagDocument).order_by(RagDocument.created_at.desc())
    count_stmt = select(func.count(RagDocument.id))
    if status_filter:
        stmt = stmt.where(RagDocument.status == status_filter)
        count_stmt = count_stmt.where(RagDocument.status == status_filter)

    total = await db.scalar(count_stmt) or 0
    docs = (
        await db.scalars(stmt.offset((page - 1) * size).limit(size))
    ).all()
    items = [await _doc_to_summary(d, db) for d in docs]
    return DocumentList(items=items, total=total, page=page, size=size)


@router.get("/documents/{doc_id}", response_model=DocumentDetail)
async def get_document(
    doc_id: int, db: AsyncSession = Depends(get_db)
) -> DocumentDetail:
    doc = await db.get(RagDocument, doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")

    summary = await _doc_to_summary(doc, db)
    return DocumentDetail(
        **summary.model_dump(),
        content_hash=doc.content_hash,
        meta=doc.meta,
        owner_id=doc.owner_id,
        error=doc.error,
    )


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    doc_id: int, db: AsyncSession = Depends(get_db)
) -> None:
    doc = await db.get(RagDocument, doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    # CASCADE 会自动删除 chunks/jobs
    await db.execute(delete(RagDocument).where(RagDocument.id == doc_id))
    await db.commit()


@router.post(
    "/documents/{doc_id}/reindex",
    response_model=DocumentUploadResponse,
    summary="重新索引（清空 chunks 后重跑流水线）",
)
async def reindex_document(
    doc_id: int,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(description="重新索引需要原始文件")],
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """重索引必须重新上传原文件（DB 不存原始字节，避免数据冗余）。"""
    doc = await db.get(RagDocument, doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "文件为空")
    new_hash = hashlib.sha256(raw).hexdigest()

    # 内容变了 → 视为新版本，建议走 upload 流程；这里只允许内容相同的 reindex
    if new_hash != doc.content_hash:
        raise HTTPException(
            409,
            f"重索引必须使用相同内容的文件（hash 不一致）。"
            f"内容已变更请走 POST /documents 走新版本流程。",
        )

    # 清掉旧 chunks
    await db.execute(delete(RagChunk).where(RagChunk.document_id == doc_id))
    doc.status = DocumentStatus.pending.value
    doc.error = None
    await db.flush()

    job = RagIngestionJob(document_id=doc_id)
    db.add(job)
    await db.flush()
    await db.commit()

    background_tasks.add_task(run_ingestion, doc.id, raw)
    return DocumentUploadResponse(
        document_id=doc.id,
        job_id=job.id,
        status=doc.status,
        message="已入队，重索引流水线启动",
    )


@router.get(
    "/documents/{doc_id}/chunks",
    response_model=list[ChunkSummary],
)
async def list_chunks(
    doc_id: int,
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> list[ChunkSummary]:
    doc = await db.get(RagDocument, doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    stmt = (
        select(RagChunk)
        .where(RagChunk.document_id == doc_id)
        .order_by(RagChunk.chunk_index)
        .offset((page - 1) * size)
        .limit(size)
    )
    chunks = (await db.scalars(stmt)).all()
    return [
        ChunkSummary(
            id=c.id,
            document_id=c.document_id,
            chunk_index=c.chunk_index,
            content=c.content,
            token_count=c.token_count,
            meta=c.meta,
        )
        for c in chunks
    ]


# ---------------- Day 23：Chunking 策略对比 ----------------


@router.get(
    "/chunking/strategies",
    response_model=list[ChunkingStrategyInfo],
    summary="列出所有 chunking 策略",
)
async def list_chunking_strategies() -> list[ChunkingStrategyInfo]:
    """前端预填表单 + tooltip 用。"""
    from app.rag.strategies import list_strategies

    return [
        ChunkingStrategyInfo(
            name=s.name,
            label=s.label,
            description=s.description,
            default_options=s.default_options,
        )
        for s in list_strategies()
    ]


@router.post(
    "/chunking/preview",
    response_model=ChunkingPreviewResponse,
    summary="多策略并行切块预览（前端可视化对比）",
)
async def chunking_preview(
    payload: ChunkingPreviewRequest,
) -> ChunkingPreviewResponse:
    """同一份文本跑多策略，返回每策略的 chunks + 统计。

    输入二选一：
        text         · 直接传文本（探测 markdown 自动用 markdown parser）
        document_id  · Day 33 前端走这条；Day 23 暂不支持，会 422
    """
    from app.rag.chunking import chunk_document_compare
    from app.rag.parsers.base import ParsedBlock, ParsedDocument
    from app.rag.parsers.markdown_parser import MarkdownParser
    from app.rag.parsers.plain_parser import PlainTextParser

    if payload.document_id is not None:
        raise HTTPException(
            status_code=422,
            detail="Day 23 暂只支持 text 输入；document_id 模式 Day 33 加",
        )
    if not payload.text or not payload.text.strip():
        raise HTTPException(400, "text 不能为空")

    raw = payload.text
    # 简单探测 markdown：是否有 # 开头的标题
    is_markdown = any(
        line.lstrip().startswith("#") for line in raw.splitlines()[:50]
    )
    parser = MarkdownParser() if is_markdown else PlainTextParser()
    try:
        parsed: ParsedDocument = parser.parse(
            raw.encode("utf-8"), filename="preview.md" if is_markdown else "preview.txt"
        )
    except Exception as e:  # noqa: BLE001
        # 兜底：当一段纯文本
        logger.warning("[preview] parser 失败 %s，退回单 block", e)
        parsed = ParsedDocument(
            title=None,
            blocks=[ParsedBlock(text=raw, metadata={})],
            doc_meta={"source_filename": "preview.txt"},
        )

    strategy_names = payload.strategies or None
    results_map = await chunk_document_compare(
        parsed,
        strategy_names=strategy_names,
        options_per_strategy=payload.options_per_strategy or None,
    )

    results: list[StrategyPreviewResult] = []
    for name, chunks in results_map.items():
        if not chunks:
            results.append(
                StrategyPreviewResult(
                    strategy=name,
                    chunks=[],
                    chunk_count=0,
                    total_chars=0,
                    avg_chars=0.0,
                    min_chars=0,
                    max_chars=0,
                    avg_tokens=None,
                    error=None,
                )
            )
            continue

        char_lens = [len(c.content) for c in chunks]
        total_chars = sum(char_lens)
        token_counts = [c.token_count for c in chunks if c.token_count is not None]
        avg_tokens = (
            sum(token_counts) / len(token_counts) if token_counts else None
        )
        results.append(
            StrategyPreviewResult(
                strategy=name,
                chunks=[
                    ChunkPreviewItem(
                        chunk_index=c.chunk_index,
                        content=c.content,
                        content_hash=c.content_hash,
                        token_count=c.token_count,
                        metadata=c.metadata,
                    )
                    for c in chunks
                ],
                chunk_count=len(chunks),
                total_chars=total_chars,
                avg_chars=total_chars / len(chunks),
                min_chars=min(char_lens),
                max_chars=max(char_lens),
                avg_tokens=avg_tokens,
            )
        )

    return ChunkingPreviewResponse(
        source="text",
        document_id=None,
        text_length=len(raw),
        results=sorted(results, key=lambda r: r.strategy),
    )


# ---------------- Day 24：多路召回搜索 ----------------


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="多路召回检索（Dense / BM25 / Hybrid）",
)
async def search(payload: SearchRequest) -> SearchResponse:
    """RAG 检索接口：支持三种召回模式 + 元数据过滤 + Parent-Child 展开。

    mode=hybrid 时：
        1. Dense（pgvector）和 BM25（rank_bm25 + jieba）并发召回 top_k*2 条
        2. RRF 融合（k=60 默认），归一化排名
        3. 可选 expand_parent：child chunk → parent chunk，给 LLM 更多上下文
    """
    import time
    from app.rag.retrievers import (
        HybridRetriever,
        MetadataFilter,
        get_retriever,
    )

    t0 = time.perf_counter()
    filters = MetadataFilter(
        level=payload.level,
        strategy=payload.strategy,
        document_ids=payload.document_ids,
    )

    if payload.mode == "hybrid":
        retriever = HybridRetriever(
            rrf_k=payload.rrf_k,
            expand_parent=payload.expand_parent,
        )
    else:
        retriever = get_retriever(payload.mode)

    results = await retriever.retrieve(
        payload.query,
        top_k=payload.top_k,
        filters=filters,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        total=len(results),
        results=[
            SearchResultItem(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                content=r.content,
                score=r.score,
                retriever=r.retriever,
                rank=r.rank,
                meta=r.meta,
            )
            for r in results
        ],
        elapsed_ms=round(elapsed_ms, 2),
    )


# ---------------- Day 25：Query 变换 ----------------


@router.post(
    "/query-transform",
    response_model=QueryTransformResponse,
    summary="Query 变换（Rewrite / HyDE / Multi-Query / Step-Back / Self-Query）",
)
async def query_transform(payload: QueryTransformRequest) -> QueryTransformResponse:
    """对原始 query 做变换，返回检索用 query 列表 + 元数据过滤建议。

    transform 参数：
        rewrite     : LLM 改写（去口语化、补全意图）
        hyde        : 生成假设文档再 embed
        multi_query : 生成 N 个语义变体
        step_back   : 抽象原则 + 具体 query 双路
        self_query  : 解析 query 提取元数据过滤条件
    """
    import time
    from app.rag.query_transformers import get_transformer

    t0 = time.perf_counter()
    transformer = get_transformer(payload.transform)

    # multi_query 支持覆盖 n 参数
    if payload.transform == "multi_query":
        from app.rag.query_transformers import MultiQueryTransformer
        transformer = MultiQueryTransformer(n=payload.n_variants)

    result = await transformer.transform(payload.query)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return QueryTransformResponse(
        original_query=payload.query,
        transform=payload.transform,
        queries=result.queries,
        filter_hints=result.filter_hints,
        reasoning=result.reasoning,
        elapsed_ms=round(elapsed_ms, 2),
    )


# ---------------- Day 26：Reranker ----------------


@router.post(
    "/rerank",
    response_model=RerankResponse,
    summary="Reranker 精排（Cross-Encoder / LLM Reranker）",
)
async def rerank(
    payload: RerankRequest, db: AsyncSession = Depends(get_db)
) -> RerankResponse:
    """对第一阶段召回的候选 chunks 做精排。

    流程：
        1. 按 chunk_ids 从 DB 取 content
        2. 调 Reranker（优先 bge-reranker-v2-m3，降级 LLM Reranker）
        3. 按 rerank_score 降序返回 top_k

    RERANKER_MODE 环境变量控制：
        local（默认）: bge-reranker-v2-m3 本地推理
        llm         : GPT-4o-mini LLM 打分
        off         : 不精排，原样返回
    """
    import time
    from app.rag.retrievers.base import RetrievedChunk
    from app.rag.rerankers import rerank_with_fallback, get_reranker

    t0 = time.perf_counter()

    # 从 DB 取 chunk 内容
    stmt = select(
        RagChunk.id,
        RagChunk.document_id,
        RagChunk.content,
        RagChunk.meta,
    ).where(RagChunk.id.in_(payload.chunk_ids))
    rows = (await db.execute(stmt)).fetchall()

    if not rows:
        raise HTTPException(404, "未找到指定 chunk_ids 中的任何 chunk")

    # 构建 RetrievedChunk（score=0，精排后覆盖）
    chunks = [
        RetrievedChunk(
            chunk_id=r[0],
            document_id=r[1],
            content=r[2],
            score=0.0,
            meta=r[3] or {},
            retriever="db_lookup",
        )
        for r in rows
    ]

    ranked = await rerank_with_fallback(
        payload.query, chunks, top_k=payload.top_k
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    reranker = get_reranker()

    return RerankResponse(
        query=payload.query,
        reranker=reranker.name,
        total=len(ranked),
        results=[
            RankedResultItem(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                content=r.content,
                score=r.score,
                rerank_score=r.rerank_score,
                rank=r.rank,
                retriever=r.retriever,
                meta=r.meta,
            )
            for r in ranked
        ],
        elapsed_ms=round(elapsed_ms, 2),
    )


# ---------------- Day 30：Generation ----------------


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="RAG 生成（压缩 + 引用 + 幻觉检测）",
)
async def generate(
    payload: GenerateRequest, db: AsyncSession = Depends(get_db)
) -> GenerateResponse:
    """完整 RAG 生成管道：

    1. 召回 chunk（用 chunk_ids 或自动 HybridRetriever）
    2. ContextCompressor：token 预算控制
    3. CitationEngine：内联 [N] 引用
    4. 可选 FaithfulnessChecker：幻觉检测
    """
    import time
    from app.rag.generation import RAGGenerator
    from app.rag.retrievers.base import RetrievedChunk, MetadataFilter

    t0 = time.perf_counter()

    # 获取 chunks
    if payload.chunk_ids:
        stmt = select(
            RagChunk.id,
            RagChunk.document_id,
            RagChunk.content,
            RagChunk.meta,
        ).where(RagChunk.id.in_(payload.chunk_ids))
        rows = (await db.execute(stmt)).fetchall()
        chunks = [
            RetrievedChunk(
                chunk_id=r[0],
                document_id=r[1],
                content=r[2],
                score=0.0,
                meta=r[3] or {},
                retriever="db_lookup",
            )
            for r in rows
        ]
    else:
        from app.rag.retrievers import HybridRetriever
        chunks = await HybridRetriever().retrieve(
            payload.query,
            top_k=payload.top_k,
            filters=MetadataFilter(),
        )

    if not chunks:
        raise HTTPException(404, "未找到相关内容，无法生成答案")

    generator = RAGGenerator(
        model=payload.model,
        max_context_tokens=payload.max_context_tokens,
        use_llm_compression=payload.use_llm_compression,
        check_faithfulness=payload.check_faithfulness,
    )
    result = await generator.generate(payload.query, chunks)

    elapsed_ms = (time.perf_counter() - t0) * 1000

    faithfulness_info: FaithfulnessInfo | None = None
    if result.faithfulness is not None:
        faithfulness_info = FaithfulnessInfo(
            score=result.faithfulness.score,
            supported_count=len(result.faithfulness.supported),
            unsupported_count=len(result.faithfulness.unsupported),
            is_faithful=result.faithfulness.is_faithful,
            unsupported_sentences=result.faithfulness.unsupported[:5],  # 最多返回 5 条
        )

    return GenerateResponse(
        query=payload.query,
        answer=result.answer,
        citations=[
            CitedChunkItem(
                ref_number=c.ref_number,
                chunk_id=c.chunk_id,
                snippet=c.snippet,
                source_url=c.source_url,
                document_id=c.document_id,
            )
            for c in result.citations
        ],
        faithfulness=faithfulness_info,
        compressed_token_count=result.compressed_context.token_count,
        original_chunk_count=result.compressed_context.original_chunk_count,
        compressed_chunk_count=result.compressed_context.compressed_chunk_count,
        model=result.model,
        elapsed_ms=round(elapsed_ms, 2),
    )


@router.get("/jobs/{job_id}", response_model=IngestionJobInfo)
async def get_job(
    job_id: int, db: AsyncSession = Depends(get_db)
) -> IngestionJobInfo:
    job = await db.get(RagIngestionJob, job_id)
    if not job:
        raise HTTPException(404, "作业不存在")
    return IngestionJobInfo(
        id=job.id,
        document_id=job.document_id,
        stage=job.stage,
        progress=job.progress,
        total_chunks=job.total_chunks,
        processed_chunks=job.processed_chunks,
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
        created_at=job.created_at,
    )


# ---------------- Day 33：Job 进度 SSE ----------------


@router.get(
    "/jobs/{job_id}/stream",
    summary="Job 进度实时推送（SSE，Day 33 前端）",
)
async def stream_job_progress(job_id: int) -> "StreamingResponse":
    """SSE：每秒轮询 job 状态，完成/失败后发 done/error 事件并关闭流。

    前端用 EventSource(`/api/rag/jobs/{id}/stream`) 接收。
    最长推送 2 分钟（120 次轮询），超时发 timeout 事件。
    """
    import asyncio
    import json as _json
    from fastapi.responses import StreamingResponse as _SR
    from app.database import AsyncSessionLocal

    async def _gen():
        for _ in range(120):
            async with AsyncSessionLocal() as poll_db:
                job = await poll_db.get(RagIngestionJob, job_id)
            if not job:
                yield (
                    f"event: error\n"
                    f"data: {_json.dumps({'message': 'job not found'})}\n\n"
                )
                return
            payload = {
                "stage": job.stage,
                "progress": job.progress,
                "total_chunks": job.total_chunks,
                "processed_chunks": job.processed_chunks,
                "error": job.error,
            }
            if job.finished_at is not None:
                evt = "error" if job.error else "done"
                yield f"event: {evt}\ndata: {_json.dumps(payload)}\n\n"
                return
            yield f"event: progress\ndata: {_json.dumps(payload)}\n\n"
            await asyncio.sleep(1.0)
        yield (
            f"event: timeout\n"
            f"data: {_json.dumps({'message': 'polling timeout after 120s'})}\n\n"
        )

    return _SR(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
