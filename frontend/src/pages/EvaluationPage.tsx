import { useCallback, useEffect, useState } from "react";
import type {
  AgentQualitySlice,
  EvalMetricStats,
  EvalSummary,
} from "../types";
import { api, ApiError } from "../api";

// Day 19 评估面板
// 数据源：GET /api/analytics/eval
//   - Ragas 离线评估聚合（faithfulness / response_relevancy / ...）
//   - 最近 20 条 agent_runs.quality_score（writer 行）
// 设计原则：
//   - 指标名按人类可读文案映射，别直接把 snake_case 甩到 UI 上
//   - NaN 单独可视化（valid_rate），不和平均分混着看
//   - Langfuse 启用时提供外链，让用户看 trace 明细

const METRIC_LABELS: Record<string, { name: string; hint: string }> = {
  faithfulness: {
    name: "Faithfulness · 忠实度",
    hint: "回答是否基于检索内容，越高越不瞎编",
  },
  response_relevancy: {
    name: "Response Relevancy · 回答切题度",
    hint: "生成内容是否回应了用户问题",
  },
  answer_relevancy: {
    name: "Answer Relevancy · 回答切题度（v0.3 旧名）",
    hint: "和 response_relevancy 等价",
  },
  llm_context_precision_with_reference: {
    name: "Context Precision · 检索精度",
    hint: "召回上下文里「有用」片段的占比（需要 reference）",
  },
};

export default function EvaluationPage() {
  const [data, setData] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const d = await api.evalSummary();
      setData(d);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "加载评估数据失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) {
    return (
      <div className="py-12 text-center text-brand-500 text-sm">加载评估数据...</div>
    );
  }
  if (error || !data) {
    return (
      <div className="py-12 text-center text-rose-600 text-sm">
        {error ?? "加载失败"}
      </div>
    );
  }

  const metricKeys = Object.keys(data.aggregates);

  return (
    <div className="space-y-6">
      {/* 顶部说明 */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-brand-900">质量评估面板</h1>
          <p className="text-sm text-brand-500 mt-1">
            Day 17 交付：Ragas 三指标离线评估 + Langfuse 分数回写 ·
            <span className="ml-1">
              报告路径：<code className="text-xs">data/ragas_report.json</code>
            </span>
          </p>
        </div>
        <button
          onClick={load}
          className="px-3 py-1.5 text-sm text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
        >
          刷新
        </button>
      </div>

      {/* 总览卡 */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="评估样本数"
          value={data.dataset_size.toString()}
          hint={data.report_exists ? "来自 ragas_report.json" : "报告未生成"}
          tone={data.report_exists ? "ok" : "warn"}
        />
        <StatCard
          label="指标数"
          value={metricKeys.length.toString()}
          hint="Ragas 聚合指标"
        />
        <StatCard
          label="最近 quality_score"
          value={data.recent_quality_scores.length.toString()}
          hint="agent_runs 回写快照"
        />
        <StatCard
          label="Langfuse"
          value={data.langfuse_host ? "启用" : "未启用"}
          hint={
            data.langfuse_host
              ? "trace 明细可查"
              : "配置 LANGFUSE_ENABLED=true 后启用"
          }
          tone={data.langfuse_host ? "ok" : "idle"}
        />
      </section>

      {/* 没有报告时的引导 */}
      {!data.report_exists && (
        <div className="px-4 py-3 bg-amber-50 border border-amber-200 rounded-md text-sm text-amber-800">
          还没生成 Ragas 报告。运行：
          <code className="block mt-1 px-2 py-1 bg-amber-100/70 rounded text-amber-900 text-xs">
            cd D:/ai_project2/agent-learning/ai-agent-project && ./.venv/Scripts/python.exe scripts/ragas_eval.py
          </code>
        </div>
      )}

      {/* 指标卡栅格 */}
      {metricKeys.length > 0 && (
        <section>
          <h2 className="text-sm font-semibold text-brand-900 mb-3">
            指标聚合
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {metricKeys.map((k) => (
              <MetricCard key={k} metricKey={k} stats={data.aggregates[k]} />
            ))}
          </div>
        </section>
      )}

      {/* 最近 quality_score 列表 */}
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <h2 className="text-sm font-semibold text-brand-900 mb-3">
          最近 quality_score（writer 行）
        </h2>
        {data.recent_quality_scores.length === 0 ? (
          <p className="text-sm text-brand-500">
            还没有回写过 quality_score。Ragas 评估脚本跑过后，writer 行会带分数。
          </p>
        ) : (
          <div className="space-y-1.5">
            {data.recent_quality_scores.map((q) => (
              <QualityRow key={`${q.task_id}-${q.started_at}`} q={q} />
            ))}
          </div>
        )}
      </section>

      {/* Langfuse 深链 */}
      {data.langfuse_host && (
        <section className="bg-brand-900 text-brand-100 rounded-lg p-5">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-white font-semibold text-sm mb-1">
                Langfuse Trace
              </h3>
              <p className="text-xs text-brand-100/80">
                每个 task 一个 trace，LLM 调用自动埋点。Token 成本明细也在这里。
              </p>
            </div>
            <a
              href={data.langfuse_host}
              target="_blank"
              rel="noreferrer"
              className="px-4 py-2 bg-accent-500 hover:bg-accent-600 text-white text-sm font-medium rounded-md"
            >
              打开 Langfuse UI ↗
            </a>
          </div>
        </section>
      )}

      {/* 面试讲法 */}
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <h3 className="text-sm font-semibold text-brand-900 mb-2">
          面试讲法（30 秒版）
        </h3>
        <p className="text-xs text-brand-700 leading-relaxed">
          Day 16 做的是「系统能不能跑」的可观测（熔断/重试/信号量），Day 17
          做的是「产出质不质量」的可观测 —— Ragas 跑 Faithfulness +
          ResponseRelevancy +
          LLMContextPrecision 三指标。NaN 不用 fillna 覆盖平均值，单独暴露
          valid_rate 让评审能看到「有效样本率」这个口径。分数按 trace_id
          回写 Langfuse，和 LLM trace 对齐；同时落一份到{" "}
          <code className="text-accent-600">agent_runs.quality_score</code>（writer 行），
          方便 SQL 直接查。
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
  tone = "neutral",
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: "ok" | "warn" | "idle" | "neutral";
}) {
  const toneClass =
    tone === "ok"
      ? "text-emerald-600"
      : tone === "warn"
      ? "text-amber-600"
      : tone === "idle"
      ? "text-brand-500"
      : "text-brand-900";

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4">
      <div className="text-xs text-brand-500">{label}</div>
      <div className={`text-2xl font-semibold mt-1 ${toneClass}`}>{value}</div>
      {hint && <div className="text-[11px] text-brand-500 mt-1">{hint}</div>}
    </div>
  );
}

function MetricCard({
  metricKey,
  stats,
}: {
  metricKey: string;
  stats: EvalMetricStats;
}) {
  const meta = METRIC_LABELS[metricKey] ?? {
    name: metricKey,
    hint: "未知指标",
  };
  const mean = stats.mean;
  const meanPct = mean !== null ? Math.round(mean * 100) : null;

  // 阈值：>=70% 绿、50~70% 橙、<50% 红（和 Ragas 常见报告口径对齐）
  const toneBar =
    meanPct === null
      ? "bg-brand-100"
      : meanPct >= 70
      ? "bg-emerald-500"
      : meanPct >= 50
      ? "bg-amber-500"
      : "bg-rose-500";

  const validPct = Math.round(stats.valid_rate * 100);

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4">
      <div className="flex items-start justify-between mb-2">
        <div>
          <h3 className="text-sm font-semibold text-brand-900">{meta.name}</h3>
          <p className="text-[11px] text-brand-500 mt-0.5">{meta.hint}</p>
        </div>
        <div className="text-right">
          <div className="text-2xl font-mono text-brand-900">
            {meanPct === null ? "-" : `${meanPct}%`}
          </div>
          <div className="text-[11px] text-brand-500">平均分</div>
        </div>
      </div>

      {/* 分数条 */}
      <div className="w-full h-2 bg-brand-100 rounded-full overflow-hidden mb-3">
        <div
          className={`h-full ${toneBar} transition-all`}
          style={{ width: `${meanPct ?? 0}%` }}
        />
      </div>

      {/* 三栏小指标 */}
      <dl className="grid grid-cols-3 gap-2 text-[11px]">
        <div>
          <dt className="text-brand-500">min</dt>
          <dd className="font-mono text-brand-900">
            {stats.min !== null ? (stats.min * 100).toFixed(1) + "%" : "-"}
          </dd>
        </div>
        <div>
          <dt className="text-brand-500">max</dt>
          <dd className="font-mono text-brand-900">
            {stats.max !== null ? (stats.max * 100).toFixed(1) + "%" : "-"}
          </dd>
        </div>
        <div>
          <dt className="text-brand-500">valid</dt>
          <dd className="font-mono text-brand-900">
            {stats.valid_count}/{stats.valid_count + stats.nan_count}{" "}
            <span className="text-brand-500">({validPct}%)</span>
          </dd>
        </div>
      </dl>
    </div>
  );
}

function QualityRow({ q }: { q: AgentQualitySlice }) {
  const score = q.quality_score;
  const pct = score !== null ? Math.round(score * 100) : null;
  const tone =
    pct === null
      ? "bg-brand-100"
      : pct >= 70
      ? "bg-emerald-500"
      : pct >= 50
      ? "bg-amber-500"
      : "bg-rose-500";
  const when = new Date(q.started_at).toLocaleString();

  return (
    <div className="flex items-center gap-3 py-1.5 border-b border-brand-100 last:border-0">
      <span className="text-xs font-mono text-brand-500 w-16">
        #{q.task_id}
      </span>
      <span className="text-xs text-brand-700 w-20 flex-shrink-0">
        {q.agent_name}
      </span>
      <div className="flex-1 h-2 bg-brand-100 rounded-full overflow-hidden">
        <div
          className={`h-full ${tone}`}
          style={{ width: `${pct ?? 0}%` }}
        />
      </div>
      <span className="text-xs font-mono text-brand-900 w-12 text-right">
        {pct === null ? "-" : `${pct}%`}
      </span>
      <span className="text-[11px] text-brand-500 hidden md:inline w-40 text-right">
        {when}
      </span>
    </div>
  );
}
