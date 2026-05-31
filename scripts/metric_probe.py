"""
Day 16 埋点端到端证据（绕开 DDG 外部依赖）
==========================================

底层逻辑：
    真实压测触发外部 DDG 限流，无法拿到干净的埋点落库证据。
    此脚本直接构造 AgentState.execution_meta（模拟节点层产出的埋点数据），
    调用 API 层的 _flush_execution_meta，验证 agent_runs 表能正确落库
    四种 status（success / failed / retried / degraded）+ error_type + retry_count。

为什么这是闭环证据：
    1. 真实节点层已经在 researcher/writer/reviewer 里写 execution_meta（见 app/agents/*.py）
    2. 真实 API 层在 /run 完成后调 _flush_execution_meta（见 app/api/agents.py:293）
    3. 本脚本等价于「节点跑完 + flush」，只是跳过了 LLM/MCP 这层外部依赖

运行：
    cd D:/ai_project2/agent-learning/ai-agent-project
    ./.venv/Scripts/python.exe scripts/metric_probe.py
"""
from __future__ import annotations

import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import cast

from app.database import SessionLocal
from app.models import Task, TaskStatus, AgentRun
from app.agents.state import AgentState
from app.api.agents import _flush_execution_meta


def build_probe_state(task_id: int) -> AgentState:
    """构造一条覆盖四种 status 的 execution_meta 列表。"""
    return cast(AgentState, {
        "task_id": task_id,
        "topic": "埋点探针",
        "platform": "wechat",
        "requirements": "-",
        "execution_meta": [
            # 1. 正常成功
            {
                "agent": "researcher",
                "status": "success",
                "error_type": None,
                "retry_count": 0,
                "duration_ms": 1234,
                "degraded": False,
                "input_summary": "topic=埋点探针",
                "output_summary": "research report 1.2k chars",
            },
            # 2. 重试后成功
            {
                "agent": "writer",
                "status": "retried",
                "error_type": "llm_timeout",
                "retry_count": 1,
                "duration_ms": 3456,
                "degraded": False,
                "input_summary": "research_content=...",
                "output_summary": "article draft 800 chars",
            },
            # 3. 降级（主路径失败，走了 fallback）
            {
                "agent": "researcher",
                "status": "degraded",
                "error_type": "mcp_unavailable",
                "retry_count": 2,
                "duration_ms": 5678,
                "degraded": True,
                "input_summary": "topic=埋点探针",
                "output_summary": "fallback pure-llm report",
            },
            # 4. 彻底失败
            {
                "agent": "reviewer",
                "status": "failed",
                "error_type": "circuit_open",
                "retry_count": 0,
                "duration_ms": 12,
                "degraded": False,
                "input_summary": "article=...",
                "output_summary": "circuit breaker OPEN, short-circuited",
            },
        ],
    })


def main() -> None:
    print("=" * 60)
    print("Day 16 埋点端到端探针")
    print("=" * 60)

    # PR-1（2026-04-20）：schema 由 Alembic 管理，脚本不再建表。
    # 运行前请确保 `alembic upgrade head` 已执行。
    db = SessionLocal()
    try:
        # ---- 1. 建一条探针 task ----
        probe_task = Task(
            topic="埋点探针",
            platform="wechat",
            requirements="metric-probe",
            status=TaskStatus.researching,
        )
        db.add(probe_task)
        db.commit()
        db.refresh(probe_task)
        task_id = probe_task.id
        print(f"\n[1/3] 建立探针 task: id={task_id}")

        # ---- 2. 构造 state 并 flush ----
        state = build_probe_state(task_id)
        print(f"[2/3] 构造 execution_meta ({len(state['execution_meta'])} 条)，调 _flush_execution_meta...")
        _flush_execution_meta(db, task_id, state)
        db.commit()

        # ---- 3. 回读 agent_runs 验证 ----
        rows = (
            db.query(AgentRun)
            .filter(AgentRun.task_id == task_id)
            .order_by(AgentRun.id)
            .all()
        )
        print(f"[3/3] 回读 agent_runs: {len(rows)} 行")
        print("-" * 60)
        print(f"{'agent':<12} {'status':<10} {'error_type':<20} {'retry':<6} {'dur_ms':<8}")
        print("-" * 60)
        for r in rows:
            status_val = r.status.value if hasattr(r.status, "value") else str(r.status)
            print(
                f"{r.agent_name:<12} {status_val:<10} "
                f"{str(r.error_type or '-'):<20} "
                f"{r.retry_count:<6} {r.duration_ms:<8}"
            )

        # ---- 断言：四种 status 都落库 ----
        statuses = {(r.status.value if hasattr(r.status, "value") else str(r.status)) for r in rows}
        expected = {"success", "retried", "degraded", "failed"}
        assert statuses == expected, f"期望 {expected}，实际 {statuses}"

        # error_type 精准落库
        by_agent = {r.agent_name + "_" + (r.error_type or "none"): r for r in rows}
        assert "writer_llm_timeout" in by_agent, "writer 应带 error_type=llm_timeout"
        assert "reviewer_circuit_open" in by_agent, "reviewer 应带 error_type=circuit_open"
        assert by_agent["writer_llm_timeout"].retry_count == 1
        assert by_agent["reviewer_circuit_open"].retry_count == 0

        print("\n" + "=" * 60)
        print("[PASS] 埋点端到端闭环：4 种 status + error_type + retry_count 全部正确落库")
        print("=" * 60)

    finally:
        db.close()


if __name__ == "__main__":
    main()
