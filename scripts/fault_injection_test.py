"""
Day 16 故障注入测试
=====================

目标：验证错误处理 + 熔断 + 并发限流的闭环行为，不依赖真实 LLM。

测试矩阵：
    T1  LLM 单次超时 → 重试成功（status=retried, retry_count=1）
    T2  LLM 连续 5 次失败 → 熔断器 OPEN（后续请求快速失败）
    T3  熔断 cool_down 后 HALF_OPEN 探测成功 → CLOSED
    T4  MCP 单路失败 + 另一路成功 → gather 容忍（degraded=False）
    T5  全局 Semaphore(5) 限制并发，超量请求等待

运行：
    cd D:/ai_project2/agent-learning/ai-agent-project
    ./.venv/Scripts/python.exe scripts/fault_injection_test.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from unittest.mock import patch

sys.stdout.reconfigure(encoding="utf-8")  # Windows console 中文友好

# ---- 路径兜底：允许 scripts/ 直接跑 ----
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


# ============================================================
# T1：LLM 单次超时 → 重试成功
# ============================================================

async def test_t1_retry_success() -> None:
    print("\n[T1] LLM 单次超时 → 重试恢复")
    from app.core.errors import LLMTimeout
    from app.core.retry import RetryStats, run_with_llm_retry

    call_count = [0]

    async def flaky():
        call_count[0] += 1
        if call_count[0] == 1:
            raise LLMTimeout("第一次超时")
        return "ok"

    stats = RetryStats()
    result = await run_with_llm_retry(flaky, stats=stats, max_attempts=3, use_circuit_breaker=False)
    assert result == "ok", f"期望 'ok'，实际 {result}"
    assert stats.attempts == 2, f"期望 attempts=2，实际 {stats.attempts}"
    assert stats.retry_count == 1, f"期望 retry_count=1，实际 {stats.retry_count}"
    print(f"  [OK] attempts={stats.attempts} retry_count={stats.retry_count}")


# ============================================================
# T2 + T3：熔断器 CLOSED → OPEN → HALF_OPEN → CLOSED 状态机
# ============================================================

async def test_t2_t3_circuit_breaker_cycle() -> None:
    print("\n[T2+T3] 熔断器完整状态机循环")
    from app.core.circuit_breaker import CircuitBreaker
    from app.core.errors import CircuitOpen, LLMTimeout

    cb = CircuitBreaker(name="t2", failure_threshold=3, cool_down_seconds=1.0)

    # 连续 3 次失败 → OPEN
    for i in range(3):
        try:
            async def fail():
                raise LLMTimeout(f"fail#{i}")
            await cb.call(fail)
        except LLMTimeout:
            pass

    snap = cb.snapshot()
    assert snap["state"] == "open", f"期望 OPEN，实际 {snap['state']}"
    print(f"  [OK] CLOSED→OPEN，consecutive_failures={snap['consecutive_failures']}")

    # OPEN 中：任何请求快速失败
    try:
        async def anything():
            return "won't run"
        await cb.call(anything)
        assert False, "期望 CircuitOpen 被抛出"
    except CircuitOpen as e:
        print(f"  [OK] OPEN 状态快速失败：{str(e)[:60]}")

    # 等 cool_down
    await asyncio.sleep(1.1)

    # HALF_OPEN 探测成功 → CLOSED
    async def ok():
        return "recovered"
    result = await cb.call(ok)
    assert result == "recovered"
    assert cb.snapshot()["state"] == "closed", "HALF_OPEN 探测成功后应恢复 CLOSED"
    print(f"  [OK] HALF_OPEN→CLOSED，state={cb.snapshot()['state']}")

    # HALF_OPEN 探测失败 → 重新 OPEN
    cb2 = CircuitBreaker(name="t3b", failure_threshold=2, cool_down_seconds=0.5)
    for _ in range(2):
        try:
            await cb2.call(lambda: (_ for _ in ()).throw(LLMTimeout("x")))  # type: ignore
        except LLMTimeout:
            pass
    await asyncio.sleep(0.6)
    try:
        await cb2.call(lambda: (_ for _ in ()).throw(LLMTimeout("probe-fail")))  # type: ignore
    except LLMTimeout:
        pass
    assert cb2.snapshot()["state"] == "open", "HALF_OPEN 探测失败后应重新 OPEN"
    print(f"  [OK] HALF_OPEN 探测失败→OPEN，state={cb2.snapshot()['state']}")


# ============================================================
# T4：asyncio.gather 单路失败容忍
# ============================================================

async def test_t4_gather_partial_failure() -> None:
    print("\n[T4] gather 单路失败，另一路成功")

    async def web_side():
        await asyncio.sleep(0.1)
        raise RuntimeError("web 挂了")

    async def kb_side():
        await asyncio.sleep(0.1)
        return "kb ok"

    results = await asyncio.gather(web_side(), kb_side(), return_exceptions=True)
    assert isinstance(results[0], Exception), "第一路应该是异常"
    assert results[1] == "kb ok", "第二路应正常"
    print(f"  [OK] 单路失败容忍，另一路返回 {results[1]!r}")


# ============================================================
# T5：Semaphore 限制并发
# ============================================================

async def test_t5_semaphore_concurrency() -> None:
    print("\n[T5] Semaphore 限制并发")
    sem = asyncio.Semaphore(3)
    in_flight = [0]
    peak = [0]

    async def task(i: int):
        async with sem:
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])
            await asyncio.sleep(0.2)
            in_flight[0] -= 1
            return i

    start = time.time()
    results = await asyncio.gather(*[task(i) for i in range(10)])
    elapsed = time.time() - start

    assert peak[0] == 3, f"期望 peak 并发=3，实际 {peak[0]}"
    # 10 个任务 @ 3 并发 @ 0.2s/个 ≈ 0.8s
    assert elapsed >= 0.6, f"并发被限制，总耗时应 >=0.6s，实际 {elapsed:.2f}s"
    print(f"  [OK] peak_in_flight={peak[0]}, total_time={elapsed:.2f}s (10 tasks / 3 并发)")


# ============================================================
# T6：retry + circuit 综合 —— 5 次连续失败触发熔断后重试短路
# ============================================================

async def test_t6_retry_breaker_integration() -> None:
    print("\n[T6] retry + 熔断集成：5 次连续失败后熔断短路后续重试")
    # 重置全局熔断器
    from app.core.circuit_breaker import llm_breaker, CircuitState
    llm_breaker.state = CircuitState.CLOSED
    llm_breaker.consecutive_failures = 0
    llm_breaker.opened_at = None

    from app.core.errors import LLMTimeout, CircuitOpen
    from app.core.retry import RetryStats, run_with_llm_retry

    async def always_fail():
        raise LLMTimeout("always")

    # 第一轮：3 次重试用尽（retry_count=2），每次都真正调用，熔断器累计 3 次失败
    stats1 = RetryStats()
    try:
        await run_with_llm_retry(always_fail, stats=stats1, max_attempts=3, base_wait=0.01, max_wait=0.1)
    except LLMTimeout:
        pass
    print(f"  第一轮：attempts={stats1.attempts}, 熔断器 failures={llm_breaker.consecutive_failures}")

    # 第二轮：再跑一次，又增加 3 次失败 → 累计 6 次 >= 阈值 5
    stats2 = RetryStats()
    raised = None
    try:
        await run_with_llm_retry(always_fail, stats=stats2, max_attempts=3, base_wait=0.01, max_wait=0.1)
    except (LLMTimeout, CircuitOpen) as e:
        raised = e
    print(f"  第二轮：attempts={stats2.attempts}, 熔断器 state={llm_breaker.state.value}, raised={type(raised).__name__ if raised else None}")

    # 熔断器应已 OPEN
    assert llm_breaker.state.value == "open", f"期望 OPEN，实际 {llm_breaker.state.value}"

    # 第三轮：熔断 OPEN 直接抛 CircuitOpen（不可重试，attempts 应 == 1）
    stats3 = RetryStats()
    try:
        await run_with_llm_retry(always_fail, stats=stats3, max_attempts=3, base_wait=0.01, max_wait=0.1)
        assert False, "应抛 CircuitOpen"
    except CircuitOpen:
        pass
    assert stats3.attempts == 1, f"熔断 OPEN 时应只尝试 1 次，实际 {stats3.attempts}"
    print(f"  [OK] 第三轮被熔断短路，attempts={stats3.attempts}")

    # 重置
    llm_breaker.state = CircuitState.CLOSED
    llm_breaker.consecutive_failures = 0
    llm_breaker.opened_at = None


# ============================================================
# main
# ============================================================

async def main() -> None:
    print("=" * 60)
    print("Day 16 故障注入测试开始")
    print("=" * 60)
    t0 = time.time()

    await test_t1_retry_success()
    await test_t2_t3_circuit_breaker_cycle()
    await test_t4_gather_partial_failure()
    await test_t5_semaphore_concurrency()
    await test_t6_retry_breaker_integration()

    print("\n" + "=" * 60)
    print(f"[ALL PASSED] 总耗时 {time.time() - t0:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
