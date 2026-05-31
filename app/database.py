"""
数据库引擎 + Session 管理
==========================

技术选型（PR-2，2026-04-20 完成异步化）：
    - SQLAlchemy 2.0 Asyncio（主链路 async）
    - PostgreSQL + asyncpg（应用请求路径）
    - PostgreSQL + psycopg v3（Alembic / 离线脚本，保持同步）
    - Schema 迁移由 Alembic 管理（`alembic upgrade head`）

为什么保留同步 engine：
    1. Alembic 生态目前最成熟的是同步 env（异步模板要写额外的 run_sync 包装）
    2. scripts/*.py 是批处理脚本，ORM 同步写法更直观，没必要硬套 async
    连接池隔离：两套 engine 各自 pool，互不干扰；生产里应用和脚本本来就跑在不同进程。

面试要点：
    Q: 为什么 AsyncSession 默认要 expire_on_commit=False？
    A: 同步 Session 在 commit 后会把对象标记 expired，下次访问属性自动触发 SELECT 刷新。
       异步场景下这种「隐式 IO」危险 —— 访问属性不能 await，只能抛 MissingGreenlet。
       所以异步会话关掉 expire_on_commit，commit 后对象保留最后值，需要最新数据时显式 await session.refresh()。

    Q: 异步 session 的 lazy loading 为什么总出问题？
    A: relationship 默认 lazy="select"，访问属性时才发 SQL；异步里这会触发 MissingGreenlet。
       解法有三：① 模型里改 lazy="selectin"（Eager 联表查询）
                ② 查询时显式 selectinload()
                ③ 路由里 await session.refresh(obj, ["article"])
       本项目在 Task 的 1:1 / 1:N 关系上统一用 ① ——  GET 详情接口本来就要全量返回，省心。
"""
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import DATABASE_URL, DEBUG

# -------- 异步 engine（主链路） --------
# 处理 FastAPI 应用的所有 HTTP 请求，利用 asyncpg 驱动实现高并发
async_engine = create_async_engine(
    DATABASE_URL,
    echo=DEBUG,
    pool_pre_ping=True,  # 每次从连接池取出连接前，先发送一个轻量级测试查询
)
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# -------- 同步 engine（Alembic / 离线脚本） --------
# 把 +asyncpg 强制换成 +psycopg，让同步生态也能用
_sync_url = DATABASE_URL.replace("+asyncpg", "+psycopg")
sync_engine = create_engine(
    _sync_url,
    echo=DEBUG,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=sync_engine)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类（SQLAlchemy 2.0 声明式写法）。"""
    pass


async def get_db():
    """FastAPI 依赖注入：每个请求获取独立的 AsyncSession。

    PR-2（2026-04-20）：主链路切异步。
    路由签名改为 `db: AsyncSession = Depends(get_db)`。
    """
    """
    在 Web 应用中，每个 HTTP 请求都需要：
        ✅ 创建一个数据库会话（Session）
        ✅ 使用该会话执行查询/写入
        ✅ 关闭会话释放连接资源
    解决方案：依赖注入
    
    async with 确保即使发生异常，session 也会被正确关闭：
    # 等价于以下逻辑（但更简洁）：
        session = AsyncSessionLocal()
        try:
            yield session  # 将 session 交给路由函数使用
        finally:
            await session.close()  # 无论是否出错，都会执行
            
    yield 的关键作用
        # 第 1 步：FastAPI 调用 get_db()
        session = AsyncSessionLocal()  # 创建会话
        
        # 第 2 步：执行到 yield，将 session 传给路由
        #          此时 get_db() "暂停"，路由开始执行
        yield session
        
        # === 路由函数在这里执行 ===
        # @router.get("/tasks")
        # async def list_tasks(db: AsyncSession = Depends(get_db)):
        #     result = await db.execute(...)  # 使用传入的 session
        #     return result
        
        # 第 3 步：路由执行完毕（或抛出异常），回到 get_db()
        #          继续执行 yield 之后的代码
        # （没有后续代码，但 async with 会触发 __aexit__）
        
        # 第 4 步：async with 退出，自动调用 await session.close()
    """
    async with AsyncSessionLocal() as session:
        yield session
