"""
任务 CRUD 接口
===============

三个接口：
    POST /api/tasks          创建内容任务
    GET  /api/tasks          任务列表（分页）
    GET  /api/tasks/{id}     任务详情（含文章 + Agent 执行记录）

PR-2（2026-04-20）：全部切成 async + asyncpg。
    - 路由签名改为 `async def ... db: AsyncSession = Depends(get_db)`
    - `db.query()` 链改为 `select() + await db.execute()`
    - 所有写操作（commit/refresh）都要 await
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Task, Article
from app.schemas import TaskCreate, TaskResponse, TaskDetail

router = APIRouter(prefix="/api/tasks", tags=["任务管理"])


@router.post("", response_model=TaskResponse, status_code=201)
async def create_task(req: TaskCreate, db: AsyncSession = Depends(get_db)):
    """创建内容任务 + 初始化空文章记录。"""
    task = Task(
        topic=req.topic,
        platform=req.platform,
        requirements=req.requirements,
        use_web_search=req.use_web_search,
        use_knowledge_search=req.use_knowledge_search,
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    # 同时创建关联的 Article 空记录，后续 Agent 逐步填充
    article = Article(task_id=task.id)
    db.add(article)
    await db.commit()

    return task


@router.get("", response_model=list[TaskResponse])
async def list_tasks(skip: int = 0, limit: int = 20, db: AsyncSession = Depends(get_db)):
    """任务列表（按创建时间倒序，支持分页）。"""
    stmt = select(Task).order_by(Task.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/{task_id}", response_model=TaskDetail)
async def get_task(task_id: int, db: AsyncSession = Depends(get_db)):
    """任务详情 —— 包含文章内容和所有 Agent 执行记录。

    relationship 在模型里设了 lazy="selectin"，一次查询就把 article 和 agent_runs
    一起拉回来，model_validate 时不需要再触发额外 SQL。
    """
    stmt = select(Task).where(Task.id == task_id)
    result = await db.execute(stmt)
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task
