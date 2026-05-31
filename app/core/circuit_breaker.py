"""
熔断器（Circuit Breaker）+ 全局并发信号量（Day 16）
=====================================================

底层逻辑（Martin Fowler Circuit Breaker 模式）：

```
            成功
     ┌────────────────────────────────┐
     │                                ▼
 ┌────────┐  连续失败>=阈值  ┌────────┐  cool_down 到期  ┌─────────┐
 │ CLOSED │ ───────────────► │  OPEN  │ ──────────────► │HALF_OPEN│
 └────────┘                  └────────┘                 └─────────┘
     ▲                            ▲                         │
     │  HALF_OPEN 成功            │  HALF_OPEN 失败         │
     └────────────────────────────┴─────────────────────────┘
```

三态含义：
    - CLOSED：正常请求，统计失败次数
    - OPEN：快速失败（抛 CircuitOpen），不调用下游，避免把下游拖死
    - HALF_OPEN：允许一个探测请求，成功关闭熔断，失败重新 OPEN

面试话术：
    Q: 为什么要熔断？有重试还不够吗？
    A: 重试是「单个请求」层面的容错；熔断是「系统」层面的保护。
       当下游真的挂了（不是抖动），重试会指数级放大流量，
       让本来能恢复的下游彻底崩溃（雷群效应）。
       熔断的核心价值：fail-fast + 给下游喘息时间。

    Q: 连续失败阈值怎么定？
    A: 看 SLA 和场景：
       - 对 LLM 这种「成功率 95%+」的服务，阈值可以设低（3-5）
       - 对不稳定的外部 API，可以放宽到 10
       - cool_down 一般 30s-60s，给下游一个重启/recovery 的窗口
       - 生产级还会加「滑动窗口」而非连续计数（比如 1 分钟内失败率 > 50% 才触发）

    Q: 为什么不用 semaphore 替代熔断？
    A: 两者解决不同问题：
       - Semaphore 限流：控制同时在跑的请求数，防自己打爆自己
       - Circuit breaker 熔断：探测下游健康度，防下游被打爆

       项目里两者配合：
       - 全局 Semaphore(10) 限制并发 task 数
       - 每个下游（LLM / MCP）各自一个 CircuitBreaker

Day 16 项目里的用法：
    - LLM 侧装 CircuitBreaker('llm', threshold=5, cool_down=30)
    - MCP 侧装 CircuitBreaker('mcp', threshold=3, cool_down=20)
    - 全局 Semaphore(MAX_CONCURRENT_TASKS=5) 在 /run 入口加
"""
from __future__ import annotations

import asyncio
import enum
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar

from app.core.errors import AgentError, CircuitOpen

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(str, enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """单个下游的熔断器。

    Attributes:
        name: 熔断器标识（用于日志和指标）
        failure_threshold: CLOSED → OPEN 的连续失败阈值
        cool_down_seconds: OPEN → HALF_OPEN 的冷却时间
        expected_exception: 仅统计这些异常类型为「失败」（默认 AgentError）
    """

    name: str
    failure_threshold: int = 5
    cool_down_seconds: float = 30.0
    expected_exception: type[BaseException] = AgentError

    # --- 运行时状态 ---
    state: CircuitState = field(default=CircuitState.CLOSED)
    consecutive_failures: int = field(default=0)  # 记录连续失败的次数（注意是"连续"，成功后会重置为0）
    opened_at: float | None = field(default=None)  # 记录熔断器切换到 OPEN 状态的时间戳（Unix 时间，单位：秒）
    # default_factory=asyncio.Lock（每个实例创建一个新锁）
    # repr=False：在打印/调试时不显示这个字段（因为 Lock 对象的字符串表示没有意义）
    # 在异步环境中，多个协程可能同时访问熔断器
    # 如果用 default，所有 CircuitBreaker 实例会共享同一个锁对象，导致 LLM 和 MCP 的熔断器互相阻塞。
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    # 熔断器的统一状态转换入口，所有状态变化都通过这个方法完成。
    # 每次状态转换都会产生一条结构化日志
    async def _transition_to(self, new_state: CircuitState) -> None:
        old = self.state
        self.state = new_state
        # 记录日志（关键的可观测性设计）
        logger.info(
            "[circuit_breaker:%s] state transition %s -> %s (failures=%d)",
            self.name, old.value, new_state.value, self.consecutive_failures,
        )

    # 在每次调用熔断器时，自动检查是否可以从 OPEN 状态切换到 HALF_OPEN 状态（允许探测请求）
    async def _maybe_half_open(self) -> None:
        """OPEN 状态下，检查是否到了 cool_down 时间。到了 → HALF_OPEN 放一个探测请求。"""
        if self.state != CircuitState.OPEN or self.opened_at is None:
            return
        if time.time() - self.opened_at >= self.cool_down_seconds:
            await self._transition_to(CircuitState.HALF_OPEN)

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        """在熔断保护下调用 fn。

        - CLOSED：直接调用，失败累计
        - OPEN：直接抛 CircuitOpen（快速失败）；到 cool_down 切 HALF_OPEN
        - HALF_OPEN：放一个探测请求，成功 → CLOSED，失败 → OPEN

        Args:
            fn: 被保护的 async 函数（无参）

        Returns:
            fn 的返回值

        Raises:
            CircuitOpen: 熔断器处于 OPEN 时直接抛出
            fn 抛出的异常：会被统计到熔断逻辑里，再重新抛出
        """
        async with self._lock:
            await self._maybe_half_open()
            if self.state == CircuitState.OPEN:
                raise CircuitOpen(
                    f"熔断器 [{self.name}] OPEN 中，已连续失败 {self.consecutive_failures} 次，"
                    f"冷却剩余 {max(0, self.cool_down_seconds - (time.time() - (self.opened_at or 0))):.1f}s"
                )
            # CLOSED 或 HALF_OPEN：允许调用
            # 因为在锁外执行 fn() 期间，状态可能发生变化（虽然概率很低），保存快照用于后续判断
            current = self.state

        # 锁外执行实际调用（避免阻塞其他协程的状态读）
        try:
            result = await fn()
        except BaseException as exc:
            async with self._lock:
                # 仅 expected_exception 家族的异常纳入统计
                if isinstance(exc, self.expected_exception):
                    self.consecutive_failures += 1
                    if self.state == CircuitState.HALF_OPEN:
                        # HALF_OPEN 探测失败 → 重新 OPEN
                        self.opened_at = time.time()
                        await self._transition_to(CircuitState.OPEN)
                    elif self.consecutive_failures >= self.failure_threshold:
                        self.opened_at = time.time()
                        await self._transition_to(CircuitState.OPEN)
            raise

        # 成功
        async with self._lock:
            if self.state == CircuitState.HALF_OPEN or current == CircuitState.HALF_OPEN:
                # HALF_OPEN 探测成功 → 恢复 CLOSED
                await self._transition_to(CircuitState.CLOSED)
            self.consecutive_failures = 0
            self.opened_at = None
        return result

    def snapshot(self) -> dict:
        """读取当前熔断器状态（用于压测/监控）。"""
        return {
            "name": self.name,
            "state": self.state.value,
            "consecutive_failures": self.consecutive_failures,
            "threshold": self.failure_threshold,
            "opened_at": self.opened_at,
        }


# ============================================================
# 模块级单例：LLM / MCP 各一个熔断器；全局 task 并发 Semaphore
# ============================================================

# LLM 熔断：连续 5 次失败触发，30s 冷却
llm_breaker = CircuitBreaker(name="llm", failure_threshold=5, cool_down_seconds=30.0)

# MCP 熔断：连续 3 次失败触发，20s 冷却
mcp_breaker = CircuitBreaker(name="mcp", failure_threshold=3, cool_down_seconds=20.0)

# 全局 task 并发信号量（防止 FastAPI 接收太多 /run 请求把 LLM quota 打爆）
MAX_CONCURRENT_TASKS = 5
task_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)


def get_breakers_snapshot() -> dict:
    """压测脚本用：一次性拿所有熔断器状态。"""
    return {
        "llm": llm_breaker.snapshot(),
        "mcp": mcp_breaker.snapshot(),
        "task_semaphore_locked": task_semaphore.locked(),
        "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
    }
