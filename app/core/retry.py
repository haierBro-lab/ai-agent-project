"""
重试装饰器 + 异常映射（Day 16）
================================

底层逻辑：
    1. 把 openai / httpx / mcp 的原生异常映射到 app.core.errors 的业务异常
    2. 用 tenacity 对「业务异常中 retryable=True」的类型包指数退避
    3. 对 retryable=False 的异常立即抛出（不浪费重试预算）

    Tenacity是一个用于Python的通用重试库，旨在简化为代码添加重试逻辑的过程，常用于网络请求或由于不稳定性导致失败的场景。
    它通过装饰器（@retry）提供强大的重试策略（如停止条件、指数退避睡眠），能显著提高代码的健壮性和容错能力。

使用示例：
    @llm_call_with_retry
    async def call_llm(llm, messages):
        return await llm.ainvoke(messages)

为什么不直接 @retry(retry_if_exception_type(openai.APITimeoutError))？
    - LLM 供应商可能换（OpenAI → Anthropic → 本地模型），原生异常类型会变
    - 一处映射，业务代码始终用 LLMTimeout / LLMRateLimited 两个语义类
    - 埋点时 error_type 字段是业务稳定标识，不受技术栈变动影响

面试话术：
    Q: 为什么用 tenacity 而不是自己写 while + sleep？
    A: tenacity 提供几个关键原语：
       - wait_exponential(multiplier=1, max=30)：指数退避，防雷群
       - retry_if_exception_type(...)：精确控制哪些异常重试
       - stop_after_attempt(N)：硬上限，避免无限重试
       - before_sleep=log_before_sleep：日志钩子，链路追踪友好
       - AsyncRetrying：原生支持 async，不阻塞事件循环
    Q: 如果重试次数用完还失败怎么办？
    A: tenacity 默认最后一次的异常会重新抛出，外层节点 catch 后走降级（fallback）。
       Day 16 的三个节点都有 fallback 路径 —— researcher 回退纯 LLM、writer/reviewer 返回降级草稿。
"""
from __future__ import annotations

import asyncio
import logging
from functools import wraps
from typing import Any, Callable, Coroutine, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random_exponential,
)

from app.core.errors import (
    AgentError,
    DBLocked,
    LLMAuthError,
    LLMError,
    LLMInvalidResponse,
    LLMRateLimited,
    LLMTimeout,
    MCPError,
    MCPUnavailable,
    NetFlaky,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ============================================================
# 重试统计容器（Day 16：给节点层喂 retry_count / error_type 埋点）
# ============================================================

class RetryStats:
    """一次 LLM/MCP 调用的重试统计容器。

    节点层创建一个 RetryStats 实例，传给 `run_with_llm_retry` 等 helper，
    helper 在每次重试时更新 attempts 和 error_types，最后节点层读取它
    填充 agent_runs 表的 status / error_type / retry_count 字段。

    为什么不用 contextvar？
        contextvar 跨协程切换时语义微妙（asyncio.gather 里多个协程共享一个上下文）。
        显式对象传递最安全，也最易测试。
    """

    # 使用 __slots__ 替代默认的 __dict__。
    # 目的：减少内存占用并提高属性访问速度。
    # 因为在一个高并发的 Agent 系统中，可能会创建成千上万个 RetryStats 实例，这种微优化在生产环境中很有意义。
    __slots__ = ("attempts", "error_types", "final_error")

    def __init__(self) -> None:
        self.attempts = 0
        self.error_types: list[str] = []
        self.final_error: AgentError | None = None

    # 这是一个只读属性。
    @property
    def retry_count(self) -> int:
        """重试次数（首次调用不算重试，所以 attempts - 1）。"""
        return max(0, self.attempts - 1)

    def record_error(self, exc: AgentError) -> None:
        self.error_types.append(exc.error_type)
        self.final_error = exc

    # 导出为字典（用于落库）
    def as_dict(self) -> dict:
        return {
            "attempts": self.attempts,
            "retry_count": self.retry_count,
            "error_types": list(self.error_types),
            "final_error": self.final_error.error_type if self.final_error else None,
        }


# ============================================================
# 异常映射：原生 → 业务语义
# ============================================================

def map_llm_exception(exc: Exception) -> LLMError:
    """把 LLM SDK 的底层异常映射到 LLMError 家族。

    识别顺序：鉴权 > 限流 > 超时 > 其他。
    不依赖 openai/anthropic 的具体类（这些包可能没装），用 `isinstance` + 字符串兜底。
    """
    exc_name = type(exc).__name__
    exc_msg = str(exc).lower()

    # --- 鉴权类：立即失败 ---
    if "authentication" in exc_msg or "invalid api key" in exc_msg or "401" in exc_msg or "403" in exc_msg:
        return LLMAuthError(f"LLM 鉴权失败：{exc}", original=exc)

    # --- 限流类：需要更长退避 ---
    if "rate limit" in exc_msg or "429" in exc_msg or "ratelimit" in exc_name.lower():
        return LLMRateLimited(f"LLM 限流：{exc}", original=exc)

    # --- 超时/连接类：标准重试 ---
    if (
        "timeout" in exc_msg
        or "timed out" in exc_msg
        or "timeout" in exc_name.lower()
        or "connection" in exc_msg
        or "connect" in exc_name.lower()
    ):
        return LLMTimeout(f"LLM 超时/连接失败：{exc}", original=exc)

    # --- JSON/格式类：不重试 ---
    if "json" in exc_msg or "validation" in exc_msg or isinstance(exc, (ValueError, KeyError)):
        return LLMInvalidResponse(f"LLM 响应格式错误：{exc}", original=exc)

    # --- 兜底：按超时处理（给一次重试机会） ---
    return LLMTimeout(f"LLM 未知异常：{exc}", original=exc)


def map_mcp_exception(exc: Exception) -> MCPError:
    """把 MCP 子进程/adapter 的异常映射到 MCPError 家族。"""
    exc_msg = str(exc).lower()
    if "broken pipe" in exc_msg or "closed" in exc_msg or "not initialized" in exc_msg:
        return MCPUnavailable(f"MCP 连接断开：{exc}", original=exc)
    # 其余视为工具业务异常（不重试）
    from app.core.errors import MCPToolError
    return MCPToolError(f"MCP 工具异常：{exc}", original=exc)


# ============================================================
# 重试装饰器
# ============================================================

# 可重试的业务异常类型（retryable=True 的子类）
_RETRYABLE_TYPES = (LLMTimeout, LLMRateLimited, MCPUnavailable, DBLocked, NetFlaky)


def _log_before_sleep(retry_state) -> None:
    """tenacity before_sleep 钩子：打印每次重试的上下文。"""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "[retry] attempt=%d sleep=%.2fs exc=%s: %s",
        retry_state.attempt_number,
        retry_state.next_action.sleep if retry_state.next_action else 0.0,
        type(exc).__name__ if exc else "None",
        str(exc)[:200] if exc else "",
    )

# 异步函数式 Helper，负责将普通的 LLM 调用包装成一个具备“自动重试、熔断保护、埋点统计”能力的健壮操作。
async def run_with_llm_retry(
    # fn: 这是一个无参的协程工厂。使用 lambda: llm.ainvoke(...) 的形式传入，方便重试机制反复调用。
    # stats: 显式传入我们在上一段代码中看到的 RetryStats 实例，用于收集数据。
    # use_circuit_breaker: 允许节点层灵活选择是否开启熔断（例如某些非关键路径可能不需要）。
    fn: Callable[[], Coroutine[Any, Any, T]],
    *,
    stats: RetryStats,
    max_attempts: int = 3,
    base_wait: float = 1.0,
    max_wait: float = 20.0,
    use_circuit_breaker: bool = True,
) -> T:
    """函数式 helper：跑一次 LLM 调用 + 自动重试 + 统计更新。

    用法（节点层推荐）：
        stats = RetryStats()
        try:
            content = await run_with_llm_retry(
                lambda: llm.ainvoke(messages), stats=stats,
            )
        except LLMError as exc:
            # 降级
            ...
        # stats.retry_count / stats.final_error 用于埋点

    对比装饰器版本：显式传 stats 让节点能读取，且可以按节点定制重试策略。
    """
    # 熔断保护：lazy import 避免 core/circuit_breaker 循环依赖
    if use_circuit_breaker:
        from app.core.circuit_breaker import llm_breaker
        breaker = llm_breaker
    else:
        breaker = None

    last_exc: AgentError | None = None
    try:
        # AsyncRetrying: tenacity 提供的异步重试管理器。
        # wait_random_exponential: 指数退避 + 随机抖动。
        # 比如第一次等 1s，第二次等 2s，第三次等 4s... 加上随机数是为了防止多个客户端同时重试导致“雷群效应”（Thundering Herd），再次打挂服务器。
        async for attempt in AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(max_attempts),
            wait=wait_random_exponential(multiplier=base_wait, max=max_wait),
            retry=retry_if_exception_type(_RETRYABLE_TYPES),
            before_sleep=_log_before_sleep,
        ):
            with attempt:
                stats.attempts += 1
                try:
                    # 熔断器包裹：OPEN 状态会立即抛 CircuitOpen（不可重试）
                    # 第一层保护（熔断）：如果开启了熔断，先问 breaker 能不能跑。
                    # 如果熔断器是 OPEN 状态，它会直接抛出 CircuitOpen 异常，根本不会去调用 fn，从而节省资源。
                    if breaker is not None:
                        return await breaker.call(fn)
                    return await fn()
                # 第二层保护（业务异常）：如果抛出的是已经映射过的 AgentError，
                # 直接记录并重新抛出，交给 tenacity 判断是否需要重试。
                except AgentError as agent_exc:
                    stats.record_error(agent_exc)
                    last_exc = agent_exc
                    raise
                # 第三层保护（原始异常）：如果抛出的是未知的原生异常（如 openai.APIError），
                # 先调用 map_llm_exception 把它转换成我们的业务异常树，再记录并抛出。
                except Exception as raw:
                    mapped = map_llm_exception(raw)
                    stats.record_error(mapped)
                    last_exc = mapped
                    raise mapped from raw
    # 如果 tenacity 耗尽了所有重试次数仍然失败，它会抛出 RetryError。
    # 优化：我们不想让上层看到 tenacity 的包装异常，而是想看到最后一次具体的业务错误（如 LLMTimeout）。
    # 所以这里把 last_exc 重新抛出去，保持异常链的清晰度。
    except RetryError as re:
        if last_exc is not None:
            raise last_exc
        raise re.last_attempt.exception()  # type: ignore[misc]
    # 不可达
    raise RuntimeError("unreachable")


# 针对 LLM 的“指数退避”重试
def llm_call_with_retry(
    max_attempts: int = 3,
    base_wait: float = 1.0,
    max_wait: float = 20.0,
) -> Callable[[Callable[..., Coroutine[Any, Any, T]]], Callable[..., Coroutine[Any, Any, T]]]:
    """装饰器：包裹 LLM 调用，自动重试 + 异常映射。

    Args:
        max_attempts: 最多尝试次数（含首次）
        base_wait: 指数退避的起始秒数
        max_wait: 单次等待上限

    Returns:
        装饰器；被装饰的函数在失败时抛出 LLMError 家族异常
    """
    def decorator(fn: Callable[..., Coroutine[Any, Any, T]]) -> Callable[..., Coroutine[Any, Any, T]]:
        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            try:
                async for attempt in AsyncRetrying(
                    reraise=True,
                    stop=stop_after_attempt(max_attempts),
                    wait=wait_random_exponential(multiplier=base_wait, max=max_wait),
                    retry=retry_if_exception_type(_RETRYABLE_TYPES),
                    before_sleep=_log_before_sleep,
                ):
                    with attempt:
                        try:
                            return await fn(*args, **kwargs)
                        except AgentError:
                            # 已经是业务异常，直接抛
                            raise
                        except Exception as raw:
                            # 底层异常 → 业务异常
                            raise map_llm_exception(raw) from raw
            except RetryError as re:
                # tenacity 理论上 reraise=True 不会走到这里，保险起见兜底
                raise re.last_attempt.exception()  # type: ignore[misc]
            # 类型系统：不可达
            raise RuntimeError("unreachable")
        return wrapper
    return decorator


# 针对 MCP 的“保守重连”重试
def mcp_call_with_retry(
    max_attempts: int = 2,
    wait_seconds: float = 2.0,
) -> Callable[[Callable[..., Coroutine[Any, Any, T]]], Callable[..., Coroutine[Any, Any, T]]]:
    """装饰器：包裹 MCP 调用，失败时重连一次再试。

    MCP 子进程重启代价不低（2-3s），所以次数保守（默认 2 次）。
    """
    def decorator(fn: Callable[..., Coroutine[Any, Any, T]]) -> Callable[..., Coroutine[Any, Any, T]]:
        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except AgentError as agent_exc:
                    if not agent_exc.retryable or attempt == max_attempts:
                        raise
                    last_exc = agent_exc
                except Exception as raw:
                    mapped = map_mcp_exception(raw)
                    if not mapped.retryable or attempt == max_attempts:
                        raise mapped from raw
                    last_exc = mapped
                logger.warning(
                    "[mcp_retry] attempt=%d failed, sleeping %.1fs: %s",
                    attempt, wait_seconds, last_exc,
                )
                await asyncio.sleep(wait_seconds)
            # 不可达
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("unreachable")
        return wrapper
    return decorator
