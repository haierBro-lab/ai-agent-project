"""
Day 19：评估 + 成本看板只读 API
=====================================

底层逻辑：
    Day 17 已完成 Langfuse 链路追踪 + Ragas 离线评估，后端契约已冻结。
    Day 19 新增的两个面板是"只读聚合"，不改 schema、不碰主链路：
        GET /api/analytics/eval  → 读 data/ragas_report.json + agent_runs.quality_score
        GET /api/analytics/cost  → 按 agent_name/status 聚合 agent_runs 现有字段

颗粒度决策：
    1. 不再造 token 表 —— Token 用量由 Langfuse 负责，前端直接链到 Langfuse UI
    2. Ragas 报告是离线产出的 JSON，直接读文件，不强行塞 DB
    3. 聚合指标在后端算好，前端只渲染，避免前端做 O(N) 计算

面试话术：
    Q: 这两个端点的延迟保证？
    A: /eval 读本地 JSON + 单表 SELECT，P99 < 50ms；/cost 是单表 GROUP BY，
       SQLite 下 1w 行内 < 100ms。不够用时加 agent_runs(task_id, agent_name) 索引。
"""
from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import config
from app.database import get_db
from app.models import AgentRun, AgentRunStatus, Task
from app.schemas import (
    AgentCostBreakdown,
    AgentQualitySlice,
    CostSummary,
    EvalMetricStats,
    EvalSampleRow,
    EvalSummary,
    StatusBreakdown,
)


router = APIRouter(prefix="/api/analytics", tags=["Day 19 · 评估与成本"])


# 与 scripts/ragas_eval.py 对齐的产出路径
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_RAGAS_REPORT_PATH = _PROJECT_ROOT / "data" / "ragas_report.json"

# Ragas 聚合结构里可能出现的指标列（和 ragas_eval.summarize 对齐）
_KNOWN_METRIC_COLS = {
    "faithfulness",
    "response_relevancy",
    "answer_relevancy",  # 兼容 v0.3 老命名
    "llm_context_precision_with_reference",
}


def _langfuse_host_if_enabled() -> str | None:
    """启用时暴露 Langfuse UI 地址；未启用返回 None。"""
    if config.LANGFUSE_ENABLED and config.LANGFUSE_HOST:
        return config.LANGFUSE_HOST
    return None


def _load_ragas_report() -> dict[str, Any] | None:
    """读取 data/ragas_report.json；不存在返回 None（不是错误）。"""
    if not _RAGAS_REPORT_PATH.exists():
        return None
    try:
        return json.loads(_RAGAS_REPORT_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # 评估脚本可能在写文件的瞬间被读——降级为"没有报告"
        return None


# ============================================================
# GET /api/analytics/eval —— Day 19 评估面板
# ============================================================

@router.get("/eval", response_model=EvalSummary)
async def get_evaluation_summary(db: AsyncSession = Depends(get_db)) -> EvalSummary:
    """评估面板数据源：Ragas 报告 + agent_runs.quality_score 快照。"""

    report = _load_ragas_report()

    # ---- 1. 聚合指标（有就用，没就返回空） ----
    aggregates: dict[str, EvalMetricStats] = {}
    rows: list[EvalSampleRow] = []
    dataset_size = 0

    if report is not None:
        dataset_size = int(report.get("dataset_size", 0))
        raw_agg = report.get("aggregates") or {}
        for metric_name, stats in raw_agg.items():
            if not isinstance(stats, dict):
                continue
            aggregates[metric_name] = EvalMetricStats(
                mean=stats.get("mean"),
                min=stats.get("min"),
                max=stats.get("max"),
                valid_count=int(stats.get("valid_count", 0) or 0),
                nan_count=int(stats.get("nan_count", 0) or 0),
                valid_rate=float(stats.get("valid_rate", 0.0) or 0.0),
            )

        # 逐样本行（用于前端散点/小表，缺字段容错）
        for r in (report.get("rows") or []):
            if not isinstance(r, dict):
                continue
            rows.append(EvalSampleRow(
                task_id=r.get("task_id"),
                faithfulness=_safe_float(r.get("faithfulness")),
                response_relevancy=_safe_float(
                    r.get("response_relevancy") or r.get("answer_relevancy")
                ),
                llm_context_precision_with_reference=_safe_float(
                    r.get("llm_context_precision_with_reference")
                ),
            ))

    # ---- 2. 最近 20 条 quality_score（只看 writer 行） ----
    stmt_recent = (
        select(AgentRun)
        .where(
            AgentRun.agent_name == "writer",
            AgentRun.quality_score.isnot(None),
        )
        .order_by(AgentRun.started_at.desc())
        .limit(20)
    )
    recent_q = (await db.execute(stmt_recent)).scalars().all()
    recent_slices = [
        AgentQualitySlice(
            task_id=run.task_id,
            agent_name=run.agent_name,
            quality_score=run.quality_score,
            started_at=run.started_at,
        )
        for run in recent_q
    ]

    return EvalSummary(
        report_exists=report is not None,
        dataset_size=dataset_size,
        aggregates=aggregates,
        rows=rows,
        recent_quality_scores=recent_slices,
        langfuse_host=_langfuse_host_if_enabled(),
    )


# ============================================================
# GET /api/analytics/cost —— Day 19 成本/运行看板
# ============================================================

@router.get("/cost", response_model=CostSummary)
async def get_cost_summary(db: AsyncSession = Depends(get_db)) -> CostSummary:
    """
    运行成本聚合：调用次数、成功率、耗时分布、降级/重试统计。

    说明：Token 用量由 Langfuse 负责（SDK 自动采集 usage_metadata），
    本端点返回 `langfuse_host` 让前端跳转外部 UI 看 Token 成本明细。
    """

    # ---- 1. 基础计数 ----
    total_tasks: int = (await db.execute(select(func.count(Task.id)))).scalar() or 0
    total_runs: int = (await db.execute(select(func.count(AgentRun.id)))).scalar() or 0

    if total_runs == 0:
        # 空库直接返回骨架，避免前端空指针
        return CostSummary(
            total_tasks=total_tasks,
            total_agent_runs=0,
            overall_success_rate=0.0,
            avg_task_duration_ms=None,
            agents=[],
            status_breakdown=[],
            langfuse_host=_langfuse_host_if_enabled(),
        )

    # ---- 2. 按 agent_name 聚合 ----
    # 小数据量 P95 在 Python 侧算；后续量大了再切 PG 原生 percentile_cont
    all_runs = (await db.execute(select(AgentRun))).scalars().all()
    by_agent: dict[str, list[AgentRun]] = defaultdict(list)
    for r in all_runs:
        by_agent[r.agent_name].append(r)

    agents: list[AgentCostBreakdown] = []
    success_total = 0
    for agent_name, runs in by_agent.items():
        success = sum(1 for r in runs if r.status == AgentRunStatus.success)
        failed = sum(1 for r in runs if r.status == AgentRunStatus.failed)
        degraded = sum(1 for r in runs if r.status == AgentRunStatus.degraded)
        retried = sum(1 for r in runs if r.status == AgentRunStatus.retried)
        success_total += success

        durations = [r.duration_ms for r in runs if r.duration_ms is not None]
        avg_dur = (sum(durations) / len(durations)) if durations else None
        p95_dur = _percentile(durations, 0.95) if durations else None
        total_dur = int(sum(durations)) if durations else 0

        agents.append(AgentCostBreakdown(
            agent_name=agent_name,
            total_runs=len(runs),
            success_runs=success,
            failed_runs=failed,
            degraded_runs=degraded,
            retried_runs=retried,
            avg_duration_ms=avg_dur,
            p95_duration_ms=p95_dur,
            total_duration_ms=total_dur,
        ))

    agents.sort(key=lambda a: a.total_runs, reverse=True)

    # ---- 3. 任务状态分布 ----
    status_rows = (
        await db.execute(
            select(Task.status, func.count(Task.id)).group_by(Task.status)
        )
    ).all()
    status_breakdown = [
        StatusBreakdown(status=s.value if hasattr(s, "value") else str(s), count=c)
        for s, c in status_rows
    ]

    # ---- 4. 整体 SLO ----
    overall_success_rate = (success_total / total_runs) if total_runs else 0.0
    # 任务平均总耗时 = 每任务下所有 agent_runs.duration_ms 之和再取均值
    task_totals: dict[int, int] = defaultdict(int)
    for r in all_runs:
        if r.duration_ms:
            task_totals[r.task_id] += r.duration_ms
    avg_task_duration_ms = (
        sum(task_totals.values()) / len(task_totals) if task_totals else None
    )

    return CostSummary(
        total_tasks=total_tasks,
        total_agent_runs=total_runs,
        overall_success_rate=round(overall_success_rate, 4),
        avg_task_duration_ms=avg_task_duration_ms,
        agents=agents,
        status_breakdown=status_breakdown,
        langfuse_host=_langfuse_host_if_enabled(),
    )


# ============================================================
# 工具函数
# ============================================================

def _safe_float(v: Any) -> float | None:
    """把 Ragas row 里的各种 NaN / None / 字符串统一成 float | None。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _percentile(values: list[int], q: float) -> float:
    """
    线性插值百分位（对齐 numpy.percentile 默认 linear 插值）。
    q: 0~1 的分位点；values 允许乱序。
    """
    if not values:
        return 0.0
    sv = sorted(values)
    n = len(sv)
    if n == 1:
        return float(sv[0])
    pos = q * (n - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return float(sv[low])
    frac = pos - low
    return float(sv[low] + (sv[high] - sv[low]) * frac)
