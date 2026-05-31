"""add task retrieval options

Revision ID: b1c2d3e4f5a6
Revises: 9f7b2d3a8c41
Create Date: 2026-04-26 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b1c2d3e4f5a6"
down_revision: Union[str, Sequence[str], None] = "9f7b2d3a8c41"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "tasks",
        sa.Column(
            "use_web_search",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
            comment="Research Agent 是否联网搜索",
        ),
    )
    op.add_column(
        "tasks",
        sa.Column(
            "use_knowledge_search",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
            comment="Research Agent 是否检索本地知识库",
        ),
    )


def downgrade() -> None:
    op.drop_column("tasks", "use_knowledge_search")
    op.drop_column("tasks", "use_web_search")
