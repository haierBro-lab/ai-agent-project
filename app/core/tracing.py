"""
Langfuse 可观测性封装（Day 17）
=====================================

底层逻辑：
    Langfuse 是「可观测性插件」，不是主链路组件。
    配置缺失 / 服务挂了 / 网络不通，都不能让业务链路挂。
    所以本模块所有函数都必须「安全降级」：Langfuse 不可用时退化为 no-op。

抓手：
    1. 统一客户端工厂：`get_tracing_client()` —— 全局单例，内部 lazy init
    2. LangGraph 胶水：`build_langchain_callback(task_id)` —— 返回 CallbackHandler 或 None
    3. 业务锚点：`trace_id_for_task(task_id)` —— 确定性 ID 映射（v4 新 API）
    4. 质量回写：`record_quality_score(trace_id, name, value, comment)` —— Day 17 Ragas 分数回写
    5. 优雅关闭：`flush()` —— 进程退出前清空 OTEL 队列

v3 → v4 关键变化（2026-03 发布）：
    - `@observe()` 仍是核心装饰器
    - `propagate_attributes()` 上下文管理器替代旧的 `update_current_trace()`
    - 默认不导出所有 spans（减少噪音）
    - 分数创建走 `langfuse.api.scores.create(...)` 命名空间

面试话术：
    Q: 为什么 Langfuse 要做降级？它挂了直接抛不是更早暴露问题吗？
    A: 要分清「业务 SLO」和「可观测性 SLO」。
       业务链路（生成文章）挂了是 P0；观测链路（Langfuse）挂了是 P2，
       不能让 P2 故障升级成 P0 故障。正确姿势是：降级 + 日志告警，
       而不是让主链路一起死。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from app import config

logger = logging.getLogger(__name__)

# ---------- 内部单例 ----------
# 为什么用模块级变量而不是 functools.lru_cache？
#   Langfuse 客户端自己就是进程级单例（get_client 内部已有单例语义），
#   这里只是缓存「初始化是否成功」的判定，省掉每次调用的 try/except 开销。
_client: Optional[Any] = None          # Langfuse 实例（v4 的 Langfuse 类型）
_initialized: bool = False             # 已初始化标志（成功/失败都算已初始化）
_available: bool = False               # 最终可用性（False → 全链路降级）


def _try_init() -> None:
    """懒加载初始化 Langfuse 客户端。失败不抛，只降级。

    底层逻辑：
        「只 init 一次」可能把 SSL 瞬时抖动固化为永久降级。
        闭环做法：**成功即定型，失败允许下次重试**。
        配置未启用或成功 auth_check 时才置 _initialized=True；
        否则保留重试窗口，避免一次网络波动把 Langfuse 永久关掉。
    """
    global _client, _initialized, _available

    if _initialized:
        return

    if not config.LANGFUSE_ENABLED:
        _initialized = True  # 配置性关闭是确定态，无需重试
        logger.info("[tracing] Langfuse 未启用（LANGFUSE_ENABLED=false 或 key 缺失），链路降级")
        return

    try:
        # v4 API：get_client 返回进程级单例，环境变量自动读取
        # 需要的 env: LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
        from langfuse import get_client

        _client = get_client()
        # auth_check 是 v4 的健康探针（网络 + key 同时验证）
        # 若服务没起来或 key 错，返回 False 而不是抛异常
        if hasattr(_client, "auth_check") and not _client.auth_check():
            logger.warning(
                "[tracing] Langfuse auth_check 失败，host=%s（服务未启动或 key 错误），本次降级，下次重试",
                config.LANGFUSE_HOST,
            )
            _client = None
            return  # 不设 _initialized，下次请求会再试

        _initialized = True  # 成功 auth，从此不再重试
        _available = True
        logger.info("[tracing] Langfuse 接入成功，host=%s", config.LANGFUSE_HOST)

    except Exception as e:
        # 吞所有异常（ImportError / 网络错 / 配置错），确保主链路不受影响
        # 瞬时网络故障时 _initialized 不设 True，下次请求自动重试
        logger.warning("[tracing] Langfuse 初始化失败，本次降级：%s", e)
        _client = None


def get_tracing_client() -> Optional[Any]:
    """
    获取 Langfuse 客户端。不可用时返回 None（调用方必须判空）。

    :return: Langfuse 实例或 None
    """
    _try_init()
    return _client if _available else None


def is_available() -> bool:
    """Langfuse 是否真正可用（用于 /health 端点暴露）。"""
    _try_init()
    return _available


# ---------- LangGraph / LangChain 胶水 ----------

def build_langchain_callback(
    task_id: str,
    user_id: Optional[str] = None,
    extra_tags: Optional[list[str]] = None,
) -> Optional[Any]:
    """
    构造 LangChain CallbackHandler，用于塞进 LangGraph `config={"callbacks": [...]}`。

    Langfuse 自动捕获：
        - 每个 LangGraph 节点 → 一个 span
        - LLM 调用的 prompt / completion / token 数
        - 异常栈

    :param task_id: 业务任务 ID，作为 tag 方便在 UI 按任务过滤
    :param user_id: 可选业务用户 ID（本项目暂无登录体系，留扩展位）
    :param extra_tags: 额外标签（如 "degraded"、"circuit_open"）
    :return: CallbackHandler 或 None（Langfuse 不可用时）
    """
    if not is_available():
        return None

    try:
        # v4 正确导入路径：langfuse.langchain
        # （v2 的 langfuse.callback 已废弃）
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()

    except Exception as e:
        logger.warning("[tracing] CallbackHandler 构造失败，降级：%s", e)
        return None


def build_callback_config(
    task_id: str,
    *,
    user_id: Optional[str] = None,
    extra_tags: Optional[list[str]] = None,
) -> dict:
    """
    一次性构造 LangGraph 调用的 config 字典（callbacks + metadata）。

    返回的 dict 可直接塞进 `graph.ainvoke(state, config=...)`。
    Langfuse 不可用时返回空 metadata，LangGraph 调用不受影响。

    :param task_id: 业务任务 ID
    :param user_id: 可选用户 ID
    :param extra_tags: 额外标签
    :return: LangGraph config 字典
    """
    handler = build_langchain_callback(task_id, user_id=user_id, extra_tags=extra_tags)

    tags = [f"task_id:{task_id}"]
    if extra_tags:
        tags.extend(extra_tags)

    metadata: dict[str, Any] = {
        "langfuse_session_id": f"task-{task_id}",
        "langfuse_tags": tags,
    }
    if user_id:
        metadata["langfuse_user_id"] = user_id

    # 关键：把 seed 化 trace_id 一起塞进去，让 handler 强制使用确定性 ID。
    # 否则 langchain callback 会自己生成随机 UUID，Ragas 离线回写时按 seed
    # 算出来的 trace_id 对不上，score 变成孤儿分数（trace 在 UI 找不到）。
    det_trace_id = trace_id_for_task(task_id)
    if det_trace_id:
        metadata["langfuse_trace_id"] = det_trace_id

    cfg: dict[str, Any] = {"metadata": metadata}
    if handler is not None:
        cfg["callbacks"] = [handler]
    return cfg


# ---------- Trace ID 与业务 ID 映射 ----------

def trace_id_for_task(task_id: str | int) -> Optional[str]:
    """
    把业务 task_id 确定性映射成 Langfuse trace_id。

    为什么要确定性？
        Ragas 评估是「离线批量」跑的，拿到评分后要回写到对应的 trace。
        如果 trace_id 是随机的，离线脚本就没法按 task 精确找到 trace 回写分数。
        v4 提供 `create_trace_id(seed=...)` 基于 seed 确定性生成 UUID。

    :param task_id: 业务 task_id（int 或 str 都行）
    :return: 32 字符十六进制 trace_id，不可用时返回 None
    """
    client = get_tracing_client()
    if client is None:
        return None
    try:
        return client.create_trace_id(seed=str(task_id))
    except Exception as e:
        logger.warning("[tracing] create_trace_id 失败，task_id=%s: %s", task_id, e)
        return None


# ---------- 质量分数回写（Ragas 集成点）----------

def record_quality_score(
    trace_id: str,
    name: str,
    value: float,
    *,
    comment: Optional[str] = None,
) -> bool:
    """
    把 Ragas 打的分数回写到对应 trace。Day 17 M3 闭环用。

    :param trace_id: 目标 trace_id（通常来自 `trace_id_for_task`）
    :param name: 分数名，如 "faithfulness" / "response_relevancy"
    :param value: 分数值（0~1），NaN 调用方需先过滤，本函数不兜底
    :param comment: 可选备注（如 "degraded_sample"）
    :return: 是否成功写入
    """
    client = get_tracing_client()
    if client is None:
        return False
    try:
        # v4 正确 API：顶层 client.create_score(...)
        # 注意：langfuse.api.scores 只有 get_by_id / get_many，没有 create —— 这是常见踩坑点。
        # 写入路径必须走 client.create_score（顶层方法）。
        client.create_score(
            trace_id=trace_id,
            name=name,
            value=value,
            comment=comment,
        )
        return True
    except Exception as e:
        logger.warning(
            "[tracing] score 写入失败 trace_id=%s name=%s: %s", trace_id, name, e
        )
        return False


# ---------- 生命周期 ----------

def flush() -> None:
    """
    强制刷新 OTEL 队列。建议在：
        - 短生命周期任务末尾（如 CLI 脚本退出前）
        - FastAPI lifespan shutdown
    调用。长驻进程可不显式调用（SDK 会定期自动 flush）。
    """
    client = get_tracing_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception as e:
        logger.warning("[tracing] flush 失败：%s", e)
