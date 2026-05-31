"""Alembic 运行时环境。

PR-1（2026-04-20）：
    - 从 app.config.DATABASE_URL 取连接串（不硬编码到 alembic.ini，避免泄密）
    - target_metadata 绑定 app.database.Base.metadata
    - compare_type=True：autogenerate 能检测列类型变化（默认只看列增减）
    - compare_server_default=True：能检测 server_default 变化
"""
import sys
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context

# 让 alembic 能 import 到项目模块
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from app.config import DATABASE_URL  # noqa: E402
from app.database import Base  # noqa: E402
# 必须 import models 以触发 Base.metadata 注册所有表
from app import models  # noqa: E402, F401
# Day 22：注册 RAG 模块的 4 张表（rag_documents/chunks/jobs/dlq）
from app.rag import models as _rag_models  # noqa: E402, F401

config = context.config

# 运行时把 DATABASE_URL 注入到 alembic 配置（覆盖 ini 里的占位符）
# PR-2：应用用 asyncpg，但 Alembic env 是同步的，换成 psycopg 同步驱动
_alembic_url = DATABASE_URL.replace("+asyncpg", "+psycopg")
config.set_main_option("sqlalchemy.url", _alembic_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """离线模式：只产生 SQL 脚本，不连 DB。"""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连 DB 执行迁移。"""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
