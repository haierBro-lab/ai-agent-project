"""长期记忆管理接口。"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.memory_service import sync_platform_memories_to_store
from app.database import get_db
from app.models import AgentMemory, AgentMemoryKind, AgentMemorySource
from app.schemas import AgentMemoryCreate, AgentMemoryResponse, AgentMemoryUpdate

router = APIRouter(prefix="/api/memories", tags=["长期记忆"])


def _parse_kind(value: str) -> AgentMemoryKind:
    try:
        return AgentMemoryKind(value)
    except ValueError:
        raise HTTPException(status_code=422, detail="kind 必须是 style_tone/avoid/feedback_rule")


def _parse_source(value: str) -> AgentMemorySource:
    try:
        return AgentMemorySource(value)
    except ValueError:
        raise HTTPException(status_code=422, detail="source 必须是 seed/manual/human_feedback")


@router.get("", response_model=list[AgentMemoryResponse])
async def list_memories(
    platform: str | None = None,
    enabled: bool | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(AgentMemory).order_by(AgentMemory.created_at.desc(), AgentMemory.id.desc())
    if platform:
        stmt = stmt.where(AgentMemory.platform == platform)
    if enabled is not None:
        stmt = stmt.where(AgentMemory.enabled.is_(enabled))
    result = await db.execute(stmt)
    return result.scalars().all()


@router.post("", response_model=AgentMemoryResponse, status_code=201)
async def create_memory(req: AgentMemoryCreate, db: AsyncSession = Depends(get_db)):
    memory = AgentMemory(
        platform=req.platform,
        kind=_parse_kind(req.kind),
        content=req.content.strip(),
        source=_parse_source(req.source),
        task_id=req.task_id,
        enabled=req.enabled,
    )
    db.add(memory)
    await db.flush()
    await sync_platform_memories_to_store(db, memory.platform)
    await db.commit()
    await db.refresh(memory)
    return memory


@router.patch("/{memory_id}", response_model=AgentMemoryResponse)
async def update_memory(
    memory_id: int,
    req: AgentMemoryUpdate,
    db: AsyncSession = Depends(get_db),
):
    memory = await db.get(AgentMemory, memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="记忆不存在")

    old_platform = memory.platform
    if req.platform is not None:
        memory.platform = req.platform
    if req.kind is not None:
        memory.kind = _parse_kind(req.kind)
    if req.content is not None:
        memory.content = req.content.strip()
    if req.enabled is not None:
        memory.enabled = req.enabled

    await db.flush()
    await sync_platform_memories_to_store(db, old_platform)
    if memory.platform != old_platform:
        await sync_platform_memories_to_store(db, memory.platform)
    await db.commit()
    await db.refresh(memory)
    return memory


@router.delete("/{memory_id}", status_code=204)
async def delete_memory(memory_id: int, db: AsyncSession = Depends(get_db)):
    memory = await db.get(AgentMemory, memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    platform = memory.platform
    await db.delete(memory)
    await db.flush()
    await sync_platform_memories_to_store(db, platform)
    await db.commit()
    return None
