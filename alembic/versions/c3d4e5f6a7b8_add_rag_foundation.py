"""add rag foundation: documents/chunks/jobs/dlq + pgvector

Revision ID: c3d4e5f6a7b8
Revises: b1c2d3e4f5a6
Create Date: 2026-04-26 00:00:00.000000

Day 22：生产级 RAG 基础设施。

要点：
    1. 启用 pgvector 扩展（CREATE EXTENSION）
    2. 启用 pg_trgm（trigram 模糊匹配，BM25 兜底用）
    3. 4 张表：rag_documents / rag_chunks / rag_ingestion_jobs / rag_ingestion_dlq
    4. 关键索引：
       - rag_chunks.embedding：HNSW (m=16, ef_construction=64)，cosine 距离
       - rag_chunks.metadata：GIN（JSONB 元数据过滤）
       - rag_chunks.content：trigram GIN（中文模糊匹配兜底）
       - rag_documents.source_uri / status / owner_id：B-tree
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "c3d4e5f6a7b8"
down_revision: Union[str, Sequence[str], None] = "b1c2d3e4f5a6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ---- 1. 扩展 ----
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    # ---- 2. rag_documents ----
    op.create_table(
        "rag_documents",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_uri", sa.String(500), nullable=False, comment="原始来源（文件名/URL/路径）"),
        sa.Column("title", sa.String(300), nullable=True),
        sa.Column("mime_type", sa.String(100), nullable=False, comment="MIME 类型"),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("status", sa.String(30), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()),
                  server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("owner_id", sa.String(100), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("content_hash", "version", name="uq_rag_documents_hash_version"),
    )
    op.create_index("ix_rag_documents_source_uri", "rag_documents", ["source_uri"])
    op.create_index("ix_rag_documents_status", "rag_documents", ["status"])
    op.create_index("ix_rag_documents_owner_id", "rag_documents", ["owner_id"])

    # ---- 3. rag_chunks ----
    # embedding 列必须用 raw SQL 加，因为 alembic 不识别 pgvector 类型
    op.create_table(
        "rag_chunks",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("parent_id", sa.BigInteger(), nullable=True),
        sa.Column("level", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()),
                  server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["document_id"], ["rag_documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["parent_id"], ["rag_chunks.id"], ondelete="SET NULL"),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_rag_chunks_doc_index"),
    )
    # pgvector 列：raw SQL
    op.execute("ALTER TABLE rag_chunks ADD COLUMN embedding vector(1536)")

    op.create_index("ix_rag_chunks_document_id", "rag_chunks", ["document_id"])
    op.create_index("ix_rag_chunks_content_hash", "rag_chunks", ["content_hash"])
    # HNSW 向量索引（cosine 距离）
    op.execute(
        "CREATE INDEX ix_rag_chunks_embedding_hnsw ON rag_chunks "
        "USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
    # JSONB GIN（元数据过滤）
    op.execute("CREATE INDEX ix_rag_chunks_metadata_gin ON rag_chunks USING gin (metadata)")
    # trigram GIN（中文模糊匹配兜底，Day 24 BM25 之外的备选）
    op.execute(
        "CREATE INDEX ix_rag_chunks_content_trgm ON rag_chunks "
        "USING gin (content gin_trgm_ops)"
    )

    # ---- 4. rag_ingestion_jobs ----
    op.create_table(
        "rag_ingestion_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("stage", sa.String(30), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("progress", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("total_chunks", sa.Integer(), nullable=True),
        sa.Column("processed_chunks", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["document_id"], ["rag_documents.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_rag_ingestion_jobs_document_id", "rag_ingestion_jobs", ["document_id"])
    op.create_index("ix_rag_ingestion_jobs_stage", "rag_ingestion_jobs", ["stage"])

    # ---- 5. rag_ingestion_dlq ----
    op.create_table(
        "rag_ingestion_dlq",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("stage", sa.String(30), nullable=False),
        sa.Column("attempt", sa.SmallInteger(), server_default=sa.text("1"), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rag_ingestion_dlq_document_id", "rag_ingestion_dlq", ["document_id"])


def downgrade() -> None:
    op.drop_index("ix_rag_ingestion_dlq_document_id", table_name="rag_ingestion_dlq")
    op.drop_table("rag_ingestion_dlq")

    op.drop_index("ix_rag_ingestion_jobs_stage", table_name="rag_ingestion_jobs")
    op.drop_index("ix_rag_ingestion_jobs_document_id", table_name="rag_ingestion_jobs")
    op.drop_table("rag_ingestion_jobs")

    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_content_trgm")
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_metadata_gin")
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_embedding_hnsw")
    op.drop_index("ix_rag_chunks_content_hash", table_name="rag_chunks")
    op.drop_index("ix_rag_chunks_document_id", table_name="rag_chunks")
    op.drop_table("rag_chunks")

    op.drop_index("ix_rag_documents_owner_id", table_name="rag_documents")
    op.drop_index("ix_rag_documents_status", table_name="rag_documents")
    op.drop_index("ix_rag_documents_source_uri", table_name="rag_documents")
    op.drop_table("rag_documents")

    # 不 drop extension：可能有别处依赖
