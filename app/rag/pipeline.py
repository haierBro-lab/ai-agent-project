"""
异步 Ingestion 流水线（Day 22）
================================

四阶段：
    parsing    → 多格式 → 纯文本 + section
    chunking   → 切块 + 元数据
    embedding  → 批量 embedding
    persisting → 写入 rag_chunks + 标记 ready

每阶段进度都更新 rag_ingestion_jobs，前端可订阅。

并发模型：
    - 同一文档内的 embedding 批并发（asyncio.gather）
    - 不同文档之间通过 FastAPI BackgroundTasks 并发
    - Day 32 切到 Celery / RQ 之前，BackgroundTasks 够用

失败处理：
    - 阶段级失败：标记 document.status=failed + job.error
    - 重试用尽：写入 rag_ingestion_dlq，便于人工重放
"""

from __future__ import annotations



import logging
import traceback
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import AsyncSessionLocal
from app.rag.chunking import Chunk, chunk_document
from app.rag.embeddings import embed_texts
from app.rag.models import (
    DocumentStatus,
    IngestionStage,
    RagChunk,
    RagDocument,
    RagIngestionDLQ,
    RagIngestionJob,
)
from app.rag.parsers import detect_parser

logger = logging.getLogger(__name__)

"""
session.flush() 和 session.commit() 的区别：
特性                          flush()                     commit()
数据库层面               发送 SQL 到数据库执行           提交事务（使更改永久生效）
事务状态                 事务仍开启，可回滚              事务结束，更改不可撤销
主键获取                 ✅ 可以获取自增 ID             ✅ 可以获取自增 ID
可见性                   当前会话可见，其他事务不可见          所有事务可见
性能                    轻量，仅执行 SQL                较重，需要写 WAL/日志
使用场景                 中间步骤、批量操作              最终确认、原子操作完成
"""
# 更新作业进度状态到数据库：
# 更新 stage（当前阶段）和 progress（进度百分比）
# 自动记录 started_at（首次进入 parsing 时）
# 自动记录 finished_at（完成或失败时）
# 使用 flush() 而非 commit()，让调用者控制事务边界
async def _set_stage(
    session: AsyncSession,
    job: RagIngestionJob,
    stage: IngestionStage,
    progress: int | None = None,
) -> None:
    """更新作业阶段（写库 + commit）。"""
    job.stage = stage.value
    if progress is not None:
        job.progress = progress
    if stage == IngestionStage.parsing and not job.started_at:
        job.started_at = datetime.utcnow()
    if stage in (IngestionStage.done, IngestionStage.failed):
        job.finished_at = datetime.utcnow()
    await session.flush()


# 更新文档处理状态：
# 通过 SQL UPDATE 语句直接修改 RagDocument.status
# 可选记录错误信息
# 同样使用 flush() 保持事务灵活性
async def _mark_doc_status(
    session: AsyncSession,
    document_id: int,
    status: DocumentStatus,
    error: str | None = None,
) -> None:
    stmt = (
        update(RagDocument)
        .where(RagDocument.id == document_id)
        .values(status=status.value, error=error)
    )
    await session.execute(stmt)
    await session.flush()


async def run_ingestion(
    document_id: int,
    raw_bytes: bytes,
) -> None:
    """完整的 ingestion 流水线（独立 session）。

    本函数被 FastAPI BackgroundTasks 调度，不复用上层请求 session
    （SSE/异步 session 寿命可能不够），自己开一个新 session。
    """
    async with AsyncSessionLocal() as session:
        # 取文档 + 创建 job
        doc = await session.get(RagDocument, document_id)
        if doc is None:
            logger.error("[rag pipeline] doc=%s 不存在，放弃", document_id)
            return

        # 创建 ingestion job 记录（用于前端进度追踪）
        job = RagIngestionJob(document_id=document_id)
        session.add(job)
        await session.flush()

        try:
            # ---- 1. parsing ----
            await _set_stage(session, job, IngestionStage.parsing, progress=5)
            await _mark_doc_status(session, document_id, DocumentStatus.parsing)
            await session.commit()

            parser, mime = detect_parser(doc.source_uri, doc.mime_type)
            parsed = parser.parse(raw_bytes, filename=doc.source_uri)

            # 回填 title（如果用户没传）
            if parsed.title and not doc.title:
                doc.title = parsed.title[:300]

            # ---- 2. chunking ----
            await _set_stage(session, job, IngestionStage.chunking, progress=20)
            await _mark_doc_status(session, document_id, DocumentStatus.chunking)
            await session.commit()

            chunks: list[Chunk] = await chunk_document(parsed)
            if not chunks:
                raise ValueError("切块结果为空，无法 embedding")

            job.total_chunks = len(chunks)
            await session.flush()

            # ---- 3. embedding ----
            await _set_stage(session, job, IngestionStage.embedding, progress=40)
            await _mark_doc_status(session, document_id, DocumentStatus.embedding)
            await session.commit()

            texts = [c.content for c in chunks]
            vectors = await embed_texts(texts)

            if len(vectors) != len(chunks):
                raise ValueError(
                    f"embedding 数量不匹配：{len(vectors)} vs {len(chunks)}"
                )

            # ---- 4. persisting ----
            for c, vec in zip(chunks, vectors):
                session.add(
                    RagChunk(
                        document_id=document_id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        content_hash=c.content_hash,
                        token_count=c.token_count,
                        meta=c.metadata,
                        embedding=vec,
                    )
                )

            job.processed_chunks = len(chunks)
            await _set_stage(session, job, IngestionStage.done, progress=100)
            await _mark_doc_status(session, document_id, DocumentStatus.ready)
            await session.commit()

            logger.info(
                "[rag pipeline] doc=%s ingested: %d chunks, mime=%s",
                document_id,
                len(chunks),
                mime,
            )

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            stack = traceback.format_exc()
            logger.exception("[rag pipeline] doc=%s 失败: %s", document_id, err)

            try:
                await session.rollback()
            except Exception:  # pragma: no cover
                pass

            # 单独事务记录失败状态 + DLQ
            async with AsyncSessionLocal() as fail_session:
                fail_job = await fail_session.get(RagIngestionJob, job.id)
                if fail_job:
                    fail_job.stage = IngestionStage.failed.value
                    fail_job.error = stack[-2000:]
                    fail_job.finished_at = datetime.utcnow()
                fail_session.add(
                    RagIngestionDLQ(
                        document_id=document_id,
                        stage=(fail_job.stage if fail_job else "unknown"),
                        attempt=1,
                        error=stack[-2000:],
                        payload={"source_uri": doc.source_uri},
                    )
                )
                await fail_session.execute(
                    update(RagDocument)
                    .where(RagDocument.id == document_id)
                    .values(
                        status=DocumentStatus.failed.value,
                        error=err[:1000],
                    )
                )
                await fail_session.commit()
