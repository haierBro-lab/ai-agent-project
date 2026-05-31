# =============================================================
# 内容运营 Agent 平台 · 生产镜像（Day 21）
# =============================================================
# 多阶段构建：
#   1. builder 阶段：用 uv 把依赖装到 /app/.venv，利用层缓存
#   2. runtime 阶段：只拷 .venv 和源码，镜像体积最小
#
# 关键点：
#   - 基础镜像用 python:3.12-slim（Debian，比 alpine 少折腾 wheel）
#   - uv 走官方 distroless 镜像的二进制 COPY，无需 pip install
#   - 先拷 pyproject.toml / uv.lock 再拷源码：改业务代码时跳过依赖层
#   - 非 root 用户启动，缩小容器被攻破后的爆炸半径
#   - MCP 子进程靠 sys.executable 拉起，镜像里要有同一个 Python
# =============================================================

# ---- Stage 1: builder ----
FROM python:3.12-slim AS builder

# uv 官方镜像只含一个二进制，体积几 MB，直接 COPY 过来
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# 编译依赖（asyncpg / psycopg[binary] 的 manylinux 轮子一般直接可用，这里留着是保险）
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 依赖层：只 COPY 清单 → 业务代码变更时这一层命中缓存
COPY pyproject.toml uv.lock ./

# --frozen：严格按 uv.lock 装，不让 uv 自己漂移版本
# --no-install-project：先只装依赖，业务代码下一步再进来
# UV_LINK_MODE=copy：跨 volume 场景下比默认 hardlink 稳
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
RUN uv sync --frozen --no-install-project --no-dev

# 业务代码 & alembic 迁移脚本
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./alembic.ini

# 再跑一次 sync 把项目本身注册进 venv（editable 安装）
RUN uv sync --frozen --no-dev

# ---- Stage 2: runtime ----
FROM python:3.12-slim AS runtime

# 运行时不需要 build-essential；只要 libpq 运行时库（psycopg/asyncpg 用）
# psycopg[binary] 自带 libpq，asyncpg 纯 Python，理论上都不需要。留 ca-certificates + curl 用于 healthcheck。
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# 非 root 用户
RUN groupadd --system app && useradd --system --gid app --home /app app

WORKDIR /app

# 从 builder 把装好的 venv 和源码一起搬过来
COPY --from=builder --chown=app:app /app /app

# RAG 缓存 / 评估产物目录：镜像里预建并 chown，非 root 才写得进；
# 运行时建议 volume 挂载到这里做持久化
RUN mkdir -p /app/data && chown -R app:app /app/data

# 让 .venv/bin 上 PATH，之后直接用 uvicorn / alembic / python 都能找到
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

# healthcheck：打根路由，5 秒超时，启动期给 30 秒预热
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/ || exit 1

# 默认跑 Web 主服务；compose 里 migrate service 会 override 成 `alembic upgrade head`
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
