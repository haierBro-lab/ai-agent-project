"""
FastAPI 应用入口
=================

启动方式：
    cd D:/ai_project2/agent-learning/ai-agent-project
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

    或者直接运行：
    python -m app.main

访问：
    API 文档：http://localhost:8000/docs
    健康检查：http://localhost:8000/

架构概览：
    ┌─────────────────────────────────────────────────┐
    │  FastAPI App                                     │
    │                                                  │
    │  /api/tasks        任务 CRUD（tasks.py）         │
    │  /api/tasks/*/run  Agent 执行（agents.py）       │
    │                                                  │
    │  ┌──────────┐  ┌──────────┐  ┌──────────┐      │
    │  │ Research  │  │  Writer  │  │ Reviewer │      │
    │  │  Agent    │  │  Agent   │  │  Agent   │      │
    │  └──────────┘  └──────────┘  └──────────┘      │
    │       ↕              ↕             ↕             │
    │  ┌──────────────────────────────────────┐       │
    │  │    LangGraph Workflow + Memory       │       │
    │  │    (checkpointer + store, Day 15)    │       │
    │  └──────────────────────────────────────┘       │
    │       ↕                                          │
    │  ┌──────────────────────────────────────┐       │
    │  │    SQLite / PostgreSQL               │       │
    │  └──────────────────────────────────────┘       │
    └─────────────────────────────────────────────────┘

Day 15 lifespan 升级：
    - startup 预热 MCP client：首请求不再吃 2-3s 冷启动
    - shutdown 时释放 MCP 子进程资源
    - 长期记忆（store）在 memory 模块加载时 bootstrap，无需额外初始化
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy import text

from app.config import APP_NAME
from app.database import async_engine
from app.api import tasks, agents, analytics, memories, rag
from app.database import AsyncSessionLocal
from app.agents.memory import initialize_memory_backends, close_memory_backends
from app.agents.memory_service import bootstrap_seed_memories
from app.agents.workflow import get_workflow


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。

    PR-1（2026-04-20）：DB schema 由 Alembic 管理，启动时不再建表。
    PR-2（2026-04-20）：自检改为 async（asyncpg 主链路）。
    未初始化/未迁移直接拒绝启动，避免跑起来再炸。
    """
    # ---- 1. DB 自检（连通 + 迁移状态） ----
    try:
        async with async_engine.connect() as conn:
            result = await conn.execute(
                text("SELECT version_num FROM alembic_version")
            )
            version = result.scalar_one_or_none()
        if version is None:
            raise RuntimeError(
                "数据库未初始化：请先执行 `alembic upgrade head`"
            )
        print(f"[OK] database connected (asyncpg), alembic revision: {version}")
    except Exception as e:
        print(f"[FATAL] database check failed: {type(e).__name__}: {e}")
        raise

    # ---- 2. 初始化 PostgreSQL 作为 LangGraph 的 checkpointer 和 store 后端 ----
    try:
        await initialize_memory_backends()
        async with AsyncSessionLocal() as session:
            await bootstrap_seed_memories(session)
            await session.commit()
        get_workflow()  # 预加载工作流实例，确保后续请求无需重复创建
        print("[OK] LangGraph persistence initialized (PostgreSQL)")
    except Exception as e:
        print(f"[FATAL] LangGraph persistence init failed: {type(e).__name__}: {e}")
        raise

    # ---- 3. 预热 MCP（Day 15：避免首请求 2-3s 冷启动） ----
    try:
        from app.agents.researcher import _get_mcp_tools
        tools = await _get_mcp_tools()
        print(f"[OK] MCP warmed up, {len(tools)} tools loaded")
    except Exception as e:
        # 不阻塞启动：MCP 失败时 researcher 会降级到纯 LLM
        print(f"[WARN] MCP warmup failed: {type(e).__name__}: {e}，将走降级路径")

    # ---- 4. 长期记忆在 initialize_memory_backends 中完成 seed ----
    print("[OK] long-term store bootstrapped (style_prefs)")

    print(f"[OK] {APP_NAME} started")
    print("[OK] docs: http://localhost:8000/docs")
    yield

    # ---- shutdown：释放 MCP 子进程 ----
    try:
        from app.agents import researcher as _r
        if _r._mcp_client is not None:
            # MultiServerMCPClient 没显式 close，但进程退出会随 FastAPI 一起回收
            # 这里留个显式 log 方便运维观察
            print("[OK] MCP client will be released on process exit")
    except Exception as e:
        print(f"[WARN] MCP shutdown hint failed: {e}")

    try:
        await close_memory_backends()
        print("[OK] LangGraph persistence closed")
    except Exception as e:
        print(f"[WARN] LangGraph persistence shutdown failed: {e}")

    print(f"[OK] {APP_NAME} shutdown")


app = FastAPI(
    title=APP_NAME,
    version="0.2.0",  # Day 15 起切到 0.2.0：记忆系统 + HITL
    description="内容运营 Agent 平台 —— 多 Agent 协作 + 长期记忆 + 人工审批",
    lifespan=lifespan,
)

# 中间件配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 路由注册
app.include_router(tasks.router)  # 任务 CRUD
app.include_router(agents.router)  # Agent 执行
app.include_router(agents._ops_router)  # 运维健康检查
app.include_router(analytics.router)  # 评估 + 成本看板（Day 19）
app.include_router(memories.router)  # 长期记忆管理
app.include_router(rag.router)  # Day 22：生产级 RAG 知识库


@app.get("/", tags=["系统"])
def health_check():
    """健康检查。"""
    return {"status": "ok", "app": APP_NAME, "version": "0.2.0"}


# Uvicorn 是一个用于 Python 的高性能、轻量级 ASGI（异步服务器网关接口）Web 服务器。
# 它基于 uvloop 和 httptools 构建，特别适合运行 FastAPI、Starlette 等现代异步框架，
# 提供闪电般的并发请求处理能力。
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, reload=True)
