"""
应用配置 —— 从环境变量 / .env 文件加载
=============================================



配置加载优先级（高 → 低）：
    1. 环境变量（部署时通过 Docker / systemd 注入）
    2. 项目根目录 .env 文件
    3. 上级目录 .env 文件（兼容 agent-learning/.env）
    4. 代码中的默认值

为什么不用 pydantic-settings？
    减少一个依赖，Day 11 聚焦架构骨架，后续可升级。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# --------------- .env 加载 ---------------
_project_root = Path(__file__).resolve().parent.parent          # ai-agent-project/
# 优先级：项目根目录 .env 覆盖上级 .env（load_dotenv 默认不覆盖已存在变量）
# 所以先加载「更专用」的项目 .env，再加载上级 .env 作为缺失补齐。
for _p in [_project_root / ".env", _project_root.parent / ".env"]:
    if _p.exists():
        load_dotenv(_p, override=False)

# --------------- OpenAI ---------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# --------------- Database ---------------
# PR-1 (2026-04-20)：从 SQLite 切到 PostgreSQL。
# PR-2 (2026-04-20)：主链路换异步驱动 asyncpg；同步 psycopg 保留给 Alembic / 离线脚本。
# 生产环境必须通过环境变量显式覆盖 DATABASE_URL。
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5433/ai_agent",
)

# --------------- Langfuse（Day 17 接入）---------------
# 底层逻辑：
#   - self-host Langfuse v3/v4 默认跑在 http://localhost:3000
#   - PUBLIC_KEY / SECRET_KEY 来自 Langfuse UI 项目设置，首次启动后手动创建
#   - LANGFUSE_ENABLED 作为熔断开关：Langfuse 挂了不应拖死主链路
# 兼容两种命名：LANGFUSE_HOST（官方 SDK 文档推荐）和 LANGFUSE_BASE_URL（常见简写）
LANGFUSE_HOST: str = (
    os.getenv("LANGFUSE_HOST")
    or os.getenv("LANGFUSE_BASE_URL")
    or "http://localhost:3000"
)
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_ENABLED: bool = (
    os.getenv("LANGFUSE_ENABLED", "true").lower() == "true"
    and bool(LANGFUSE_PUBLIC_KEY)
    and bool(LANGFUSE_SECRET_KEY)
)

# --------------- App ---------------
APP_NAME: str = "内容运营 Agent 平台"
DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
