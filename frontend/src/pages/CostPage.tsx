import { useCallback, useEffect, useState } from "react";
import type {
  AgentCostBreakdown,
  CostSummary,
  StatusBreakdown,
} from "../types";
import { api, ApiError } from "../api";

// Day 19 成本 / 运行看板
// 数据源：GET /api/analytics/cost
// 说明：Token 成本不在 DB（没埋点），走 Langfuse UI；
//       这里展示"运行成本"：调用次数 / 成功率 / 耗时分布 / 降级率

const AGENT_COLORS: Record<string, string> = {
  researcher: "bg-sky-500",
  writer: "bg-emerald-500",
  reviewer: "bg-violet-500",
  human_reviewer: "bg-amber-500",
  approve_gate: "bg-brand-500",
};

const STATUS_COLORS: Record<string, string> = {
  approved: "bg-emerald-500",
  awaiting_approval: "bg-amber-500",
  pending: "bg-brand-300",
  researching: "bg-sky-400",
  writing: "bg-sky-500",
  reviewing: "bg-violet-500",
  rejected: "bg-rose-500",
  failed: "bg-rose-700",
  published: "bg-emerald-600",
};

export default function CostPage() {
  const [data, setData] = useState<CostSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const d = await api.costSummary();
      setData(d);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "加载成本数据失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) {
    return (
      <div className="py-12 text-center text-brand-500 text-sm">加载运行成本...</div>
    );
  }
  if (error || !data) {
    return (
      <div className="py-12 text-center text-rose-600 text-sm">
        {error ?? "加载失败"}
      </div>
    );
  }

  const successPct = Math.round(data.overall_success_rate * 100);
  const successTone =
    successPct >= 95
      ? "text-emerald-600"
      : successPct >= 80
      ? "text-amber-600"
      : "text-rose-600";

  const statusTotal = data.status_breakdown.reduce(
    (s, x) => s + x.count,
    0
  );

  return (
    <div className="space-y-6">
      {/* 顶部 */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-brand-900">运行成本看板</h1>
          <p className="text-sm text-brand-500 mt-1">
            按 Agent 聚合 agent_runs · 成功率 / 耗时 P95 / 降级占比 · Token
            明细见 Langfuse
          </p>
        </div>
        <button
          onClick={load}
          className="px-3 py-1.5 text-sm text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
        >
          刷新
        </button>
      </div>

      {/* 总览 4 卡 */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="任务总数"
          value={data.total_tasks.toString()}
          hint="tasks 表"
        />
        <StatCard
          label="Agent 调用总次数"
          value={data.total_agent_runs.toString()}
          hint="agent_runs 表"
        />
        <StatCard
          label="整体成功率"
          value={`${successPct}%`}
          hint="success / total"
          valueClass={successTone}
        />
        <StatCard
          label="任务平均耗时"
          value={
            data.avg_task_duration_ms
              ? fmtDuration(data.avg_task_duration_ms)
              : "-"
          }
          hint="每任务所有 agent_runs 耗时之和"
        />
      </section>

      {/* 按 Agent 聚合 */}
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <h2 className="text-sm font-semibold text-brand-900 mb-3">
          按 Agent 聚合
        </h2>
        {data.agents.length === 0 ? (
          <p className="text-sm text-brand-500">
            还没有 agent_runs 数据。跑一个任务后再来看。
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-brand-500 border-b border-brand-100 text-xs">
                  <th className="py-2 pr-3 font-medium">Agent</th>
                  <th className="py-2 pr-3 font-medium text-right">调用</th>
                  <th className="py-2 pr-3 font-medium">成功率</th>
                  <th className="py-2 pr-3 font-medium text-right">
                    avg 耗时
                  </th>
                  <th className="py-2 pr-3 font-medium text-right">
                    P95 耗时
                  </th>
                  <th className="py-2 pr-3 font-medium">失败 / 降级 / 重试</th>
                </tr>
              </thead>
              <tbody>
                {data.agents.map((a) => (
                  <AgentRow key={a.agent_name} a={a} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 状态分布 */}
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <h2 className="text-sm font-semibold text-brand-900 mb-3">
          任务状态分布
          <span className="ml-2 text-xs text-brand-500 font-normal">
            · 共 {statusTotal} 个任务
          </span>
        </h2>
        {data.status_breakdown.length === 0 ? (
          <p className="text-sm text-brand-500">暂无数据。</p>
        ) : (
          <>
            {/* 条形总览 */}
            <div className="flex h-3 rounded-full overflow-hidden mb-3 bg-brand-100">
              {data.status_breakdown.map((s) => {
                const pct = statusTotal ? (s.count / statusTotal) * 100 : 0;
                const color = STATUS_COLORS[s.status] ?? "bg-brand-500";
                return (
                  <div
                    key={s.status}
                    className={color}
                    style={{ width: `${pct}%` }}
                    title={`${s.status} · ${s.count}`}
                  />
                );
              })}
            </div>
            {/* 图例 */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
              {data.status_breakdown.map((s) => (
                <StatusLegend key={s.status} s={s} total={statusTotal} />
              ))}
            </div>
          </>
        )}
      </section>

      {/* Token 成本：Langfuse 外链 or 引导 */}
      <section className="bg-brand-900 text-brand-100 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h3 className="text-white font-semibold text-sm mb-1">
              Token 成本明细
            </h3>
            <p className="text-xs text-brand-100/80 leading-relaxed">
              Token 统计由 Langfuse 负责（SDK 自动采集 LLM 调用的
              usage_metadata），不落 SQLite。
              {data.langfuse_host
                ? " 启用中，点右边按钮看 Token 趋势 + 单次调用成本。"
                : " 未启用 —— 配置 LANGFUSE_ENABLED=true 后前端自动出现入口。"}
            </p>
          </div>
          {data.langfuse_host ? (
            <a
              href={data.langfuse_host}
              target="_blank"
              rel="noreferrer"
              className="flex-shrink-0 px-4 py-2 bg-accent-500 hover:bg-accent-600 text-white text-sm font-medium rounded-md"
            >
              打开 Langfuse ↗
            </a>
          ) : (
            <span className="flex-shrink-0 px-4 py-2 bg-brand-700 text-brand-100/70 text-sm rounded-md">
              未启用
            </span>
          )}
        </div>
      </section>

      {/* 面试讲法 */}
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <h3 className="text-sm font-semibold text-brand-900 mb-2">
          面试讲法（30 秒版）
        </h3>
        <p className="text-xs text-brand-700 leading-relaxed">
          成本观测分两层：一层是<strong>运行成本</strong>（调用次数 / 耗时 /
          降级），在后端 agent_runs 就能 SQL
          聚合出来，适合做内部 SLO；另一层是<strong>Token 成本</strong>
          ，是外部 LLM 的消耗，走 Langfuse。前者本页展示，后者外链。这样切的原因是
          agent_runs 不扛 Token 明细的写入压力，Langfuse 走 OTEL 批量上报更合理。
          P95 耗时在 Python 侧用线性插值算，SQLite 没原生 percentile_cont。
        </p>
      </section>
    </div>
  );
}

// ------------------------------------------------------------
// 子组件
// ------------------------------------------------------------

function StatCard({
  label,
  value,
  hint,
  valueClass = "text-brand-900",
}: {
  label: string;
  value: string;
  hint?: string;
  valueClass?: string;
}) {
  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4">
      <div className="text-xs text-brand-500">{label}</div>
      <div className={`text-2xl font-semibold mt-1 ${valueClass}`}>{value}</div>
      {hint && <div className="text-[11px] text-brand-500 mt-1">{hint}</div>}
    </div>
  );
}

function AgentRow({ a }: { a: AgentCostBreakdown }) {
  const successRate = a.total_runs ? a.success_runs / a.total_runs : 0;
  const pct = Math.round(successRate * 100);
  const tone =
    pct >= 95
      ? "bg-emerald-500"
      : pct >= 80
      ? "bg-amber-500"
      : "bg-rose-500";
  const dot = AGENT_COLORS[a.agent_name] ?? "bg-brand-500";

  return (
    <tr className="border-b border-brand-100 last:border-0 text-brand-700">
      <td className="py-2 pr-3">
        <span className="inline-flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${dot}`} />
          <span className="font-mono">{a.agent_name}</span>
        </span>
      </td>
      <td className="py-2 pr-3 text-right font-mono">{a.total_runs}</td>
      <td className="py-2 pr-3">
        <div className="flex items-center gap-2">
          <div className="flex-1 h-1.5 bg-brand-100 rounded-full overflow-hidden min-w-[60px]">
            <div className={`h-full ${tone}`} style={{ width: `${pct}%` }} />
          </div>
          <span className="text-xs font-mono text-brand-900 w-10 text-right">
            {pct}%
          </span>
        </div>
      </td>
      <td className="py-2 pr-3 text-right font-mono text-xs">
        {a.avg_duration_ms ? fmtDuration(a.avg_duration_ms) : "-"}
      </td>
      <td className="py-2 pr-3 text-right font-mono text-xs">
        {a.p95_duration_ms ? fmtDuration(a.p95_duration_ms) : "-"}
      </td>
      <td className="py-2 pr-3 text-xs">
        <span className="text-rose-600">{a.failed_runs}</span>
        <span className="text-brand-500 mx-1">/</span>
        <span className="text-amber-600">{a.degraded_runs}</span>
        <span className="text-brand-500 mx-1">/</span>
        <span className="text-sky-600">{a.retried_runs}</span>
      </td>
    </tr>
  );
}

function StatusLegend({
  s,
  total,
}: {
  s: StatusBreakdown;
  total: number;
}) {
  const pct = total ? Math.round((s.count / total) * 100) : 0;
  const color = STATUS_COLORS[s.status] ?? "bg-brand-500";
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className={`w-2 h-2 rounded-full ${color}`} />
      <span className="font-mono text-brand-700">{s.status}</span>
      <span className="text-brand-500 ml-auto">
        {s.count} <span className="text-[10px]">({pct}%)</span>
      </span>
    </div>
  );
}

function fmtDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const rs = Math.round(s % 60);
  return `${m}m${rs}s`;
}
