"""
RAG 模块 ORM 模型（Day 22）
============================

四张表：
    rag_documents          文档元信息（含版本、hash、状态、权限预留）
    rag_chunks             切块 + 1536 维向量（pgvector）
    rag_ingestion_jobs     异步流水线作业状态
    rag_ingestion_dlq      死信队列（重试用尽后落地，便于人工排查）

设计要点（面试重点）：
    1. **多版本共存**：source_uri + version 表达文档版本演进。
       上传同一文件覆盖时 version+1，老版本标 superseded（不删，可回溯）。
    2. **去重**：rag_documents.content_hash 在同 version 内唯一，
       完全相同内容直接拒收，避免重复 embedding 烧钱。
    3. **幂等切块**：rag_chunks 上 (document_id, chunk_index) 唯一约束，
       重跑流水线不会产生重复 chunk。
    4. **Parent-Child 预留**：parent_id + level 字段为 Day 23 的
       Hierarchical / Parent-Child Chunking 留位（leaf level=0，summary level=1+）。
    5. **HNSW 索引**：rag_chunks.embedding 用 pgvector 的 HNSW 索引
       （m=16, ef_construction=64），千万级以下检索 < 50ms。
    6. **死信队列（DLQ）**：tenacity 重试用尽后写 dlq 表，
       便于运维定期巡检 + 手动重放。

为什么字段名叫 `meta` 不叫 `metadata`？
    SQLAlchemy DeclarativeBase 自带 metadata 属性，模型同名会冲突。
    DB 列名仍可叫 metadata（通过 mapped_column 的 name 参数）。
"""
from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from app.database import Base


# ============================================================
# 枚举：文档状态 / 流水线阶段
# ============================================================


class DocumentStatus(str, enum.Enum):
    """文档生命周期状态机。

    pending     刚创建，等流水线消费
    parsing     正在解析（PDF/DOCX → 文本）
    chunking    正在切块
    embedding   正在批量调 embedding API
    ready       全链路就绪，可被检索
    failed      流水线失败（error 字段记原因）
    superseded  被同 source_uri 的新版本替代，保留只读
    """

    pending = "pending"
    parsing = "parsing"
    chunking = "chunking"
    embedding = "embedding"
    ready = "ready"
    failed = "failed"
    superseded = "superseded"


class IngestionStage(str, enum.Enum):
    """Ingestion 流水线阶段（用于 ingestion_jobs.stage）。"""

    pending = "pending"
    parsing = "parsing"
    chunking = "chunking"
    embedding = "embedding"
    done = "done"
    failed = "failed"


# ============================================================
# 表 1：rag_documents —— 文档元信息
# ============================================================


class RagDocument(Base):
    """RAG 知识库文档。

    一条记录代表「一个文件的一个版本」。重复上传同名文件 → version+1。
    """

    __tablename__ = "rag_documents"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_uri: Mapped[str] = mapped_column(
        String(500), index=True, comment="原始来源（文件名/URL/路径）"
    )
    title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    mime_type: Mapped[str] = mapped_column(String(100), comment="MIME 类型")
    size_bytes: Mapped[int] = mapped_column(BigInteger, comment="原始字节数")
    content_hash: Mapped[str] = mapped_column(
        String(64), comment="原始内容 sha256（用于去重）"
    )
    version: Mapped[int] = mapped_column(
        Integer, default=1, server_default="1", comment="同 source_uri 多版本"
    )
    # 注意：使用字符串而不是 SQLAlchemy Enum，避免 PG ENUM 类型与 Alembic 兼容问题
    # （之前 TaskStatus 用过 Enum，downgrade 时踩过 DROP TYPE 坑）
    status: Mapped[str] = mapped_column(
        String(30),
        default=DocumentStatus.pending.value,
        server_default=DocumentStatus.pending.value,
        index=True,
        comment="见 DocumentStatus 枚举",
    )
    # SQLAlchemy DeclarativeBase 占用了 metadata 名字，所以 ORM 字段叫 meta，
    # DB 列名仍用 metadata（通过 mapped_column 的第一个参数指定）
    meta: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default="{}",
        comment="自定义元数据：tags / source_url / 章节 / 业务字段等",
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(100), nullable=True, index=True, comment="拥有者（Day 32 文档级权限用）"
    )
    error: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="失败原因（status=failed 时填充）"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["RagChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="RagChunk.chunk_index",
    )
    jobs: Mapped[list["RagIngestionJob"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="RagIngestionJob.created_at.desc()",
    )

    __table_args__ = (
        UniqueConstraint(
            "content_hash", "version", name="uq_rag_documents_hash_version"
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<RagDocument #{self.id} {self.source_uri} v{self.version} "
            f"[{self.status}]>"
        )


# ============================================================
# 表 2：rag_chunks —— 切块 + 向量
# ============================================================


class RagChunk(Base):
    """文档切块。

    embedding 列用 pgvector 的 vector(1536) 类型，对应 OpenAI
    text-embedding-3-small 的输出维度。HNSW 索引在迁移里建。
    """

    __tablename__ = "rag_chunks"

    # chunk 数量可能千万级，主键用 BigInteger
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("rag_documents.id", ondelete="CASCADE"), index=True
    )
    parent_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("rag_chunks.id", ondelete="SET NULL"),
        nullable=True,
        comment="Day 23 Parent-Child / Hierarchical 切块用",
    )
    level: Mapped[int] = mapped_column(
        SmallInteger,
        default=0,
        server_default="0",
        comment="Hierarchical 层级：0=leaf（叶子可检索），1+=summary",
    )
    chunk_index: Mapped[int] = mapped_column(
        Integer, comment="同文档内序号（用于稳定排序）"
    )
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(
        String(64), index=True, comment="内容 sha256（增量更新去重用）"
    )
    token_count: Mapped[int | None] = mapped_column(
        Integer, nullable=True, comment="tiktoken 计数"
    )
    meta: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default="{}",
        comment="section_path / page_no / source_offset / 业务字段",
    )
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(1536),
        nullable=True,
        comment="OpenAI text-embedding-3-small 1536 维",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    document: Mapped["RagDocument"] = relationship(back_populates="chunks")

    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_rag_chunks_doc_index"
        ),
    )

    def __repr__(self) -> str:
        preview = self.content[:30].replace("\n", " ") if self.content else ""
        return f"<RagChunk #{self.id} doc={self.document_id} idx={self.chunk_index} '{preview}'>"


# ============================================================
# 表 3：rag_ingestion_jobs —— 异步流水线状态
# ============================================================


class RagIngestionJob(Base):
    """Ingestion 流水线作业状态。

    一份文档 = 一个 job（重新索引会创建新 job）。前端通过 SSE 订阅
    progress 字段实时显示进度。
    """

    __tablename__ = "rag_ingestion_jobs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("rag_documents.id", ondelete="CASCADE"), index=True
    )
    stage: Mapped[str] = mapped_column(
        String(30),
        default=IngestionStage.pending.value,
        server_default=IngestionStage.pending.value,
        index=True,
        comment="见 IngestionStage 枚举",
    )
    progress: Mapped[int] = mapped_column(
        SmallInteger,
        default=0,
        server_default="0",
        comment="0-100 整数百分比",
    )
    total_chunks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    processed_chunks: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    document: Mapped["RagDocument"] = relationship(back_populates="jobs")

    def __repr__(self) -> str:
        return (
            f"<RagIngestionJob #{self.id} doc={self.document_id} "
            f"{self.stage} {self.progress}%>"
        )


# ============================================================
# 表 4：rag_ingestion_dlq —— 死信队列
# ============================================================


class RagIngestionDLQ(Base):
    """死信队列：重试用尽后的失败记录，供人工排查 + 重放。

    弱外键设计：document_id 不加 FK，因为文档可能被删除了，但 DLQ
    仍然要保留作为审计依据。
    """

    __tablename__ = "rag_ingestion_dlq"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, index=True, comment="弱外键，文档删除后仍保留"
    )
    stage: Mapped[str] = mapped_column(
        String(30), comment="失败发生在哪个阶段"
    )
    attempt: Mapped[int] = mapped_column(
        SmallInteger, default=1, server_default="1", comment="尝试次数"
    )
    error: Mapped[str] = mapped_column(Text, comment="完整异常堆栈")
    payload: Mapped[dict | None] = mapped_column(
        JSONB, nullable=True, comment="重放需要的上下文（chunk_index / batch 等）"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    def __repr__(self) -> str:
        return (
            f"<RagIngestionDLQ #{self.id} doc={self.document_id} "
            f"{self.stage} attempt={self.attempt}>"
        )
