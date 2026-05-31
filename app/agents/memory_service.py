"""产品化长期记忆服务。

业务 DB 保存可管理明细；LangGraph Store 保存按平台聚合后的 prompt 缓存。
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.memory import get_bootstrap_style_prefs, put_style_prefs_value
from app.models import (
    AgentMemory,
    AgentMemoryKind,
    AgentMemorySource,
)

MAX_FEEDBACK_RULES = 20


def _enum_value(value: Any) -> str:
    return getattr(value, "value", str(value))


def build_store_value_from_memories(memories: Iterable[Any]) -> dict:
    """把 DB 记忆明细聚合为 LangGraph Store 的平台缓存结构。"""
    tones: list[str] = []
    avoid: list[str] = []
    learned_feedback: list[dict] = []

    for memory in memories:
        content = str(getattr(memory, "content", "") or "").strip()
        if not content:
            continue
        kind = _enum_value(getattr(memory, "kind", "feedback_rule"))
        if kind == AgentMemoryKind.style_tone.value:
            tones.append(content)
        elif kind == AgentMemoryKind.avoid.value:
            avoid.append(content)
        else:
            created_at = getattr(memory, "created_at", None)
            if isinstance(created_at, datetime):
                created_at_value = created_at.isoformat()
            else:
                created_at_value = None
            learned_feedback.append(
                {
                    "id": getattr(memory, "id", None),
                    "text": content,
                    "source": _enum_value(getattr(memory, "source", "manual")),
                    "task_id": getattr(memory, "task_id", None),
                    "created_at": created_at_value,
                }
            )

    return {
        "tone": "\n".join(tones),
        "avoid": avoid,
        "learned_feedback": learned_feedback[-MAX_FEEDBACK_RULES:],
    }


async def list_enabled_memories(db: AsyncSession, platform: str) -> list[AgentMemory]:
    stmt = (
        select(AgentMemory)
        .where(AgentMemory.platform == platform, AgentMemory.enabled.is_(True))
        .order_by(AgentMemory.created_at.asc(), AgentMemory.id.asc())
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def sync_platform_memories_to_store(db: AsyncSession, platform: str) -> dict:
    """从 DB 重建指定平台缓存并写入 LangGraph Store。"""
    memories = await list_enabled_memories(db, platform)
    value = build_store_value_from_memories(memories)
    await put_style_prefs_value(platform, value)
    now = datetime.now()
    for memory in memories:
        memory.synced_at = now
    return value


async def create_memory_from_feedback(
    db: AsyncSession,
    *,
    platform: str,
    feedback: str,
    task_id: int,
) -> AgentMemory | None:
    """把人工打回反馈保存为长期记忆。"""
    content = feedback.strip()
    if not content:
        return None
    memory = AgentMemory(
        platform=platform,
        kind=AgentMemoryKind.feedback_rule,
        content=content,
        source=AgentMemorySource.human_feedback,
        task_id=task_id,
        enabled=True,
    )
    db.add(memory)
    await db.flush()
    return memory


async def bootstrap_seed_memories(db: AsyncSession) -> None:
    """把内置默认偏好写入业务 DB，并同步到 LangGraph Store。

    只补缺失的 seed，不覆盖用户编辑的手动/反馈记忆。
    """
    existing_result = await db.execute(
        select(AgentMemory).where(AgentMemory.source == AgentMemorySource.seed)
    )
    existing = {
        (row.platform, _enum_value(row.kind), row.content)
        for row in existing_result.scalars().all()
    }
    touched_platforms: set[str] = set()
    for platform, prefs in get_bootstrap_style_prefs().items():
        tone = str(prefs.get("tone", "") or "").strip()
        if tone and (platform, AgentMemoryKind.style_tone.value, tone) not in existing:
            db.add(
                AgentMemory(
                    platform=platform,
                    kind=AgentMemoryKind.style_tone,
                    content=tone,
                    source=AgentMemorySource.seed,
                    enabled=True,
                )
            )
            touched_platforms.add(platform)
        for avoid in prefs.get("avoid", []) or []:
            content = str(avoid).strip()
            if content and (platform, AgentMemoryKind.avoid.value, content) not in existing:
                db.add(
                    AgentMemory(
                        platform=platform,
                        kind=AgentMemoryKind.avoid,
                        content=content,
                        source=AgentMemorySource.seed,
                        enabled=True,
                    )
                )
                touched_platforms.add(platform)

    await db.flush()
    for platform in set(get_bootstrap_style_prefs()) | touched_platforms:
        await sync_platform_memories_to_store(db, platform)
