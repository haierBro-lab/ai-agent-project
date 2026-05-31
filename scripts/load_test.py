"""
Day 16 真实并发压测
======================

目标：对跑起来的 FastAPI 实例真实施压，验证 Day 16 的三层防护机制都在工作：
    1. asyncio.Semaphore 限流（MAX_CONCURRENT_TASKS=5）
    2. 熔断器在异常场景下 OPEN
    3. agent_runs 表的 status/error_type/retry_count 正常落库

使用方式（两个终端）：

    终端 A - 启动服务：
        cd D:/ai_project2/agent-learning/ai-agent-project
        ./.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000

    终端 B - 执行压测：
        ./.venv/Scripts/python.exe scripts/load_test.py --n-tasks 8

参数：
    --base-url  服务地址，默认 http://localhost:8000
    --n-tasks   并发发的 task 数，默认 8
    --topic     所有 task 共用的主题，默认「AI Agent 错误处理与熔断」

观测输出：
    - 每个 task 的耗时 + next_action
    - 压测期间的熔断器 snapshot（OPS health endpoint）
    - agent_runs 表里各 status 的分布
    - 断言：成功率 + P95 延迟在合理区间
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter

import httpx

# ---- Windows console 中文 ----
sys.stdout.reconfigure(encoding="utf-8")

# ---- sys.path 兜底 ----
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


# ============================================================
# 辅助函数
# ============================================================

async def create_task(client: httpx.AsyncClient, topic: str, idx: int) -> int:
    """POST /api/tasks 创建一个任务，返回 task_id。"""
    resp = await client.post(
        "/api/tasks",
        json={
            "topic": f"{topic} #{idx}",
            "platform": "wechat",
            "requirements": "压测用任务，生成 300 字以内简短内容即可",
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["id"]


async def run_task(
    client: httpx.AsyncClient, task_id: int, idx: int,
) -> dict:
    """POST /api/tasks/{id}/run，返回执行结果摘要。"""
    start = time.time()
    try:
        resp = await client.post(
            f"/api/tasks/{task_id}/run",
            json={"stream": False},
            timeout=180.0,     # Agent 工作流可能跑 60-120s
        )
        duration = time.time() - start
        status_code = resp.status_code
        if status_code == 200:
            body = resp.json()
            return {
                "idx": idx,
                "task_id": task_id,
                "duration": duration,
                "status": "ok",
                "next_action": body.get("next_action", "?"),
                "review_score": body.get("task", {}).get("article", {}).get("review_score"),
            }
        elif status_code == 503:
            return {"idx": idx, "task_id": task_id, "duration": duration, "status": "circuit_open"}
        else:
            return {
                "idx": idx, "task_id": task_id, "duration": duration,
                "status": f"http_{status_code}",
                "detail": resp.text[:200],
            }
    except Exception as e:
        return {
            "idx": idx, "task_id": task_id,
            "duration": time.time() - start,
            "status": "exception",
            "detail": f"{type(e).__name__}: {e}",
        }


async def poll_health(client: httpx.AsyncClient, interval: float, stop_event: asyncio.Event) -> list[dict]:
    """后台协程：定期抓 /api/ops/health，记录熔断器/信号量峰值。"""
    samples: list[dict] = []
    while not stop_event.is_set():
        try:
            resp = await client.get("/api/ops/health", timeout=5.0)
            if resp.status_code == 200:
                snap = resp.json()
                snap["ts"] = time.time()
                samples.append(snap)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue
    return samples


async def query_agent_runs(client: httpx.AsyncClient, task_ids: list[int]) -> list[dict]:
    """通过 /api/tasks/{id} 拉每个 task 的详情，汇总 agent_runs。"""
    rows: list[dict] = []
    for tid in task_ids:
        try:
            resp = await client.get(f"/api/tasks/{tid}", timeout=10.0)
            if resp.status_code == 200:
                detail = resp.json()
                for run in detail.get("agent_runs", []):
                    rows.append(run)
        except Exception:
            pass
    return rows


def percentile(xs: list[float], pct: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(pct / 100 * (len(xs) - 1)))))
    return xs[k]


# ============================================================
# main
# ============================================================

async def run_load_test(base_url: str, n_tasks: int, topic: str) -> None:
    print("=" * 70)
    print(f"Day 16 真实并发压测 | base={base_url} | n_tasks={n_tasks}")
    print("=" * 70)

    async with httpx.AsyncClient(base_url=base_url) as client:
        # ---- 0. 健康检查 ----
        try:
            health = await client.get("/api/ops/health", timeout=5.0)
            health.raise_for_status()
            init_snap = health.json()
            print(f"\n[OPS] 初始快照：{init_snap}")
        except Exception as e:
            print(f"[ERROR] 无法连通 {base_url}，请先启动 uvicorn：{e}")
            return

        # ---- 1. 批量创建 task ----
        print(f"\n[1/3] 创建 {n_tasks} 个 task...")
        create_t0 = time.time()
        task_ids = await asyncio.gather(
            *[create_task(client, topic, i) for i in range(n_tasks)]
        )
        print(f"  [OK] 创建耗时 {time.time() - create_t0:.2f}s，task_ids={task_ids}")

        # ---- 2. 并发 run + 后台 poll health ----
        print(f"\n[2/3] 并发发起 {n_tasks} 个 /run 请求（Semaphore 限流 5）...")
        stop_event = asyncio.Event()
        poll_task = asyncio.create_task(poll_health(client, interval=1.0, stop_event=stop_event))

        run_t0 = time.time()
        results = await asyncio.gather(
            *[run_task(client, tid, i) for i, tid in enumerate(task_ids)]
        )
        total_elapsed = time.time() - run_t0

        stop_event.set()
        samples = await poll_task

        # ---- 3. 汇总指标 ----
        print(f"\n[3/3] 压测结果汇总（总耗时 {total_elapsed:.2f}s）")
        print("-" * 70)

        status_counter = Counter(r["status"] for r in results)
        print(f"  状态分布：{dict(status_counter)}")

        durations = [r["duration"] for r in results if r["status"] == "ok"]
        if durations:
            avg = sum(durations) / len(durations)
            print(
                f"  成功任务延迟：min={min(durations):.2f}s "
                f"avg={avg:.2f}s "
                f"p50={percentile(durations, 50):.2f}s "
                f"p95={percentile(durations, 95):.2f}s "
                f"max={max(durations):.2f}s"
            )

        # Semaphore 限流验证：总耗时应显著大于「单任务延迟」（因为并发被限制）
        if durations and n_tasks > 5:
            single_avg = avg
            expected_min = single_avg * (n_tasks / 5) * 0.6  # 保守下限
            if total_elapsed >= expected_min:
                print(f"  [OK] 并发被限流：总耗时 {total_elapsed:.1f}s >= 期望下限 {expected_min:.1f}s")
            else:
                print(f"  [WARN] 总耗时 {total_elapsed:.1f}s 低于预期 {expected_min:.1f}s，限流可能没生效")

        # ---- 熔断器观测 ----
        print(f"\n[OPS] 压测期间共采样 {len(samples)} 次健康快照")
        llm_states = Counter(s["llm"]["state"] for s in samples)
        mcp_states = Counter(s["mcp"]["state"] for s in samples)
        sem_locked = sum(1 for s in samples if s.get("task_semaphore_locked"))
        print(f"  LLM 熔断器状态分布：{dict(llm_states)}")
        print(f"  MCP 熔断器状态分布：{dict(mcp_states)}")
        print(f"  Semaphore 锁定次数：{sem_locked}/{len(samples)}")

        # ---- agent_runs 埋点验证 ----
        print(f"\n[埋点] 拉取 {n_tasks} 个 task 的 agent_runs...")
        runs = await query_agent_runs(client, task_ids)
        run_status = Counter(r.get("status", "?") for r in runs)
        retried_count = sum(1 for r in runs if (r.get("retry_count") or 0) > 0)
        degraded_count = sum(1 for r in runs if r.get("status") == "degraded")
        error_types = Counter(r.get("error_type") for r in runs if r.get("error_type"))
        print(f"  agent_runs 总数：{len(runs)}")
        print(f"  status 分布：{dict(run_status)}")
        print(f"  retry_count>0 的记录：{retried_count}")
        print(f"  degraded 记录：{degraded_count}")
        if error_types:
            print(f"  error_type 分布：{dict(error_types)}")

        # ---- 断言：核心链路可用 ----
        success_rate = status_counter.get("ok", 0) / max(1, n_tasks)
        print(f"\n  成功率：{success_rate:.1%}")

        print("\n" + "=" * 70)
        if success_rate >= 0.5:
            print("[PASS] Day 16 压测基本通过（成功率 >= 50%）")
        else:
            print("[FAIL] 成功率过低，可能 LLM 服务不可用或 quota 耗尽")
        print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--n-tasks", type=int, default=8)
    parser.add_argument("--topic", default="AI Agent 错误处理与熔断")
    args = parser.parse_args()

    asyncio.run(run_load_test(args.base_url, args.n_tasks, args.topic))
