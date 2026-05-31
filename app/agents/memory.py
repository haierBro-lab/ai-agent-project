"""
记忆系统（Day 15 -> 持久化版）
================================

本模块统一管理 LangGraph 的两类持久化资源：
    1. checkpointer：保存 thread 维度的 workflow checkpoint
    2. store：保存跨任务复用的长期记忆（如平台风格偏好）

修复点（2026-04-20）：
    - 由 InMemorySaver / InMemoryStore 切到 PostgreSQL 持久化实现
    - FastAPI startup 显式初始化，shutdown 显式释放连接
    - 风格偏好 seed 改为幂等写入，不覆盖已有值
"""
from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack
from typing import Any

from sqlalchemy.engine import make_url

from app.config import DATABASE_URL


# ---- 运行时持久化对象（startup 后赋值）----
checkpointer: Any | None = None
store: Any | None = None

_persistence_stack: AsyncExitStack | None = None  # 用于统一管理异步资源的生命周期
_persistence_initialized: bool = False  # 防止重复初始化


# ---- namespace 约定 ----
# 定义 Store 的层级命名空间，类似文件路径结构，避免键名冲突。
STYLE_PREFS_NS: tuple[str, ...] = ("content_agent", "style_prefs")


# ---- 预置平台风格偏好（跨任务复用的「历史学习」样本） ----
_BOOTSTRAP_PREFS: dict[str, dict] = {
    "wechat": {
        "tone": "干货+权威，开头 3 句话内必须抛出强冲突点或数据",
        "avoid": ["标题党空洞", "段落长于 4 行", "口水话"],
    },
    "xiaohongshu": {
        "tone": "闺蜜种草，emoji 密度高，用「姐妹们」「亲测」拉近距离",
        "avoid": ["说教", "长段论证", "行业术语堆砌"],
    },
    "zhihu": {
        "tone": "先亮观点后论证，引用数据/论文时标明来源，逻辑严密",
        "avoid": ["情绪化", "无依据断言", "鸡汤收尾"],
    },
    "weibo": {
        "tone": "一针见血，带话题标签，140 字内完成核心观点",
        "avoid": ["长段展开", "无立场", "官方腔"],
    },
}


def get_bootstrap_style_prefs() -> dict[str, dict]:
    """返回内置默认风格偏好 seed。调用方不得原地修改。"""
    return {platform: dict(value) for platform, value in _BOOTSTRAP_PREFS.items()}


def _build_persistence_conn_string() -> str:
    """把 SQLAlchemy DATABASE_URL 规范化成 LangGraph 可用的 PostgreSQL 连接串。"""
    raw = os.getenv("LANGGRAPH_PERSISTENCE_URI", "").strip() or DATABASE_URL
    url = make_url(raw)
    if "+" in url.drivername:
        url = url.set(drivername=url.drivername.split("+", 1)[0])
    return url.render_as_string(hide_password=False)


def ensure_compatible_event_loop_policy() -> None:
    """Windows 下 psycopg async 需要 SelectorEventLoopPolicy。"""
    selector_policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if os.name == "nt" and selector_policy is not None:
        asyncio.set_event_loop_policy(selector_policy())


ensure_compatible_event_loop_policy()


def _require_store() -> Any:
    if store is None:
        raise RuntimeError("LangGraph store 未初始化，请先执行 initialize_memory_backends()")
    return store


def _require_checkpointer() -> Any:
    if checkpointer is None:
        raise RuntimeError(
            "LangGraph checkpointer 未初始化，请先执行 initialize_memory_backends()"
        )
    return checkpointer


async def _store_get(namespace: tuple[str, ...], key: str):
    current_store = _require_store()
    if hasattr(current_store, "aget"):
        return await current_store.aget(namespace, key)
    return current_store.get(namespace, key)


async def _store_put(namespace: tuple[str, ...], key: str, value: dict) -> None:
    current_store = _require_store()
    if hasattr(current_store, "aput"):
        await current_store.aput(namespace, key, value)
        return
    current_store.put(namespace, key, value)


async def put_style_prefs_value(platform: str, value: dict) -> None:
    """写入指定平台的聚合风格偏好缓存。"""
    await _store_put(STYLE_PREFS_NS, platform, value)


async def bootstrap_style_prefs() -> None:
    """把预置风格偏好写入 store，仅在 key 缺失时插入。"""
    for platform, value in _BOOTSTRAP_PREFS.items():
        existing = await _store_get(STYLE_PREFS_NS, platform)
        if existing is None or existing.value is None:
            await _store_put(STYLE_PREFS_NS, platform, value)


async def load_style_prefs_text(platform: str) -> str:
    """从 store 读取指定平台的风格偏好，拼成 prompt 可读文本。"""
    item = await _store_get(STYLE_PREFS_NS, platform)
    if item is None or item.value is None:
        return ""
    value = item.value
    tone = value.get("tone", "")
    avoid = value.get("avoid", [])
    if not tone and not avoid:
        return ""
    lines = [f"【长期记忆 · {platform} 风格偏好】"]
    if tone:
        lines.append(f"- 基调：{tone}")
    if avoid:
        lines.append("- 必须避免：" + "; ".join(avoid))
    learned_feedback = value.get("learned_feedback", [])
    if learned_feedback:
        lines.append("- 人工沉淀规则：")
        for feedback in learned_feedback[:8]:
            if isinstance(feedback, dict):
                text = str(feedback.get("text", "")).strip()
            else:
                text = str(feedback).strip()
            if text:
                lines.append(f"  - {text}")
    return "\n".join(lines)


async def initialize_memory_backends() -> None:
    """初始化 PostgreSQL 持久化后端并执行幂等 seed。"""
    global checkpointer, store, _persistence_stack, _persistence_initialized

    if _persistence_initialized:
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres import AsyncPostgresStore

    ensure_compatible_event_loop_policy()
    conn_string = _build_persistence_conn_string()
    stack = AsyncExitStack()
    try:
        persistent_store = await stack.enter_async_context(
            AsyncPostgresStore.from_conn_string(conn_string)
        )
        persistent_checkpointer = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(conn_string)
        )

        await persistent_store.setup()
        await persistent_checkpointer.setup()

        store = persistent_store
        checkpointer = persistent_checkpointer
        _persistence_stack = stack

        await bootstrap_style_prefs()
        _persistence_initialized = True
    except Exception:
        await stack.aclose()
        raise


async def close_memory_backends() -> None:
    """关闭持久化连接并重置运行时对象。"""
    global checkpointer, store, _persistence_stack, _persistence_initialized

    if _persistence_stack is not None:
        await _persistence_stack.aclose()

    checkpointer = None
    store = None
    _persistence_stack = None
    _persistence_initialized = False


def get_checkpointer() -> Any:
    """返回已初始化的 checkpointer。"""
    return _require_checkpointer()


def get_store() -> Any:
    """返回已初始化的 store。"""
    return _require_store()
