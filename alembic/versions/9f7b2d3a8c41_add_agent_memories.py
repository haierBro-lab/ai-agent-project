"""add agent memories

Revision ID: 9f7b2d3a8c41
Revises: cb7c3832ea4e
Create Date: 2026-04-25 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "9f7b2d3a8c41"
down_revision: Union[str, Sequence[str], None] = "cb7c3832ea4e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "agent_memories",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("platform", sa.String(length=50), nullable=False, comment="目标平台"),
        sa.Column(
            "kind",
            sa.Enum("style_tone", "avoid", "feedback_rule", name="agentmemorykind"),
            nullable=False,
            comment="记忆类型：style_tone/avoid/feedback_rule",
        ),
        sa.Column("content", sa.Text(), nullable=False, comment="记忆内容"),
        sa.Column(
            "source",
            sa.Enum("seed", "manual", "human_feedback", name="agentmemorysource"),
            nullable=False,
            comment="来源：seed/manual/human_feedback",
        ),
        sa.Column("task_id", sa.Integer(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("synced_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["task_id"], ["tasks.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_agent_memories_platform", "agent_memories", ["platform"])
    op.create_index("ix_agent_memories_enabled", "agent_memories", ["enabled"])


def downgrade() -> None:
    op.drop_index("ix_agent_memories_enabled", table_name="agent_memories")
    op.drop_index("ix_agent_memories_platform", table_name="agent_memories")
    op.drop_table("agent_memories")
    op.execute("DROP TYPE IF EXISTS agentmemorysource")
    op.execute("DROP TYPE IF EXISTS agentmemorykind")
