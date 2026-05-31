import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import type { RagDocumentList, RagDocumentSummary, SearchResponse, SearchResultItem } from "../types";
import { api, ApiError } from "../api";

type ActiveTab = "eval" | "gt" | "ab" | "cost";

// ------------------------------------------------------------
// 主页面
// ------------------------------------------------------------

export default function RagEvalPage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("eval");

  const tabs: { key: ActiveTab; label: string }[] = [
    { key: "eval", label: "评估面板" },
    { key: "gt", label: "Ground Truth 标注" },
    { key: "ab", label: "A/B 对比" },
    { key: "cost", label: "成本看板" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-brand-900">RAG 评估中心</h1>
        <p className="text-sm text-brand-500 mt-1">
          Day 36 交付 · Ragas 评估 / Ground Truth 标注 / 检索 A/B 对比 / 成本统计
        </p>
      </div>

      {/* Tab 导航 */}
      <div className="flex gap-1 border-b border-brand-100">
        {tabs.map((t) => (
          <button
            key={t.key}
            onClick={() => setActiveTab(t.key)}
            className={`px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors ${
              activeTab === t.key
                ? "border-accent-500 text-accent-600"
                : "border-transparent text-brand-500 hover:text-brand-700"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {activeTab === "eval" && <EvalPanel />}
      {activeTab === "gt" && <GTAnnotator />}
      {activeTab === "ab" && <ABTestPanel />}
      {activeTab === "cost" && <CostBoard />}
    </div>
  );
}

// ------------------------------------------------------------
// 公共子组件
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

// ------------------------------------------------------------
// Tab 1: 评估面板
// ------------------------------------------------------------

function EvalPanel() {
  const navigate = useNavigate();
  const [totalDocs, setTotalDocs] = useState<number | null>(null);
  const [readyDocs, setReadyDocs] = useState<number | null>(null);
  const [failedDocs, setFailedDocs] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [all, ready, failed] = await Promise.all([
        api.listDocuments(1, 1),
        api.listDocuments(1, 1, "ready"),
        api.listDocuments(1, 1, "failed"),
      ]);
      setTotalDocs(all.total);
      setReadyDocs(ready.total);
      setFailedDocs(failed.total);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "加载文档统计失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div className="space-y-6">
      {/* 顶部说明 */}
      <div className="px-4 py-3 bg-brand-50 border border-brand-100 rounded-lg text-sm text-brand-700 leading-relaxed">
        RAG 评估基于 <strong>Ragas</strong> 框架，核心指标：
        <span className="ml-1 font-mono text-accent-600">Faithfulness</span>（回答忠实度）·
        <span className="ml-1 font-mono text-accent-600">Response Relevancy</span>（回答切题度）·
        <span className="ml-1 font-mono text-accent-600">Context Precision</span>（检索精度，需 Ground Truth）
      </div>

      {/* 统计卡 */}
      {error ? (
        <div className="text-sm text-rose-600 py-4">{error}</div>
      ) : (
        <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <StatCard
            label="总文档数"
            value={loading ? "…" : String(totalDocs ?? "-")}
            hint="全部已上传文档"
          />
          <StatCard
            label="总 Chunk 数"
            value="见各文档"
            hint="进入文档详情查看"
            tone="idle"
          />
          <StatCard
            label="Ready 文档"
            value={loading ? "…" : String(readyDocs ?? "-")}
            hint="已完成 Embedding"
            tone={readyDocs != null && readyDocs > 0 ? "ok" : "idle"}
          />
          <StatCard
            label="失败文档"
            value={loading ? "…" : String(failedDocs ?? "-")}
            hint="Ingestion 报错"
            tone={failedDocs != null && failedDocs > 0 ? "warn" : "ok"}
          />
        </section>
      )}

      {/* 运行说明 */}
      <div className="px-4 py-3 bg-amber-50 border border-amber-200 rounded-md text-sm text-amber-800">
        Ragas 评估需运行评估脚本，完整指标见{" "}
        <span className="font-mono text-xs">/eval</span> 页面：
        <code className="block mt-1 px-2 py-1 bg-amber-100/70 rounded text-amber-900 text-xs">
          cd D:/ai_project2/agent-learning/ai-agent-project && ./.venv/Scripts/python.exe scripts/ragas_eval.py
        </code>
      </div>

      {/* 跳转链接 */}
      <div className="flex items-center gap-3">
        <button
          onClick={() => navigate("/eval")}
          className="px-4 py-2 bg-accent-500 hover:bg-accent-600 text-white text-sm font-medium rounded-md"
        >
          查看完整 Ragas 评估 →
        </button>
        <button
          onClick={load}
          className="px-3 py-2 text-sm text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
        >
          刷新统计
        </button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------
// Tab 2: Ground Truth 标注
// ------------------------------------------------------------

interface GTEntry {
  id: number;
  query: string;
  reference_answer: string;
  document_ids: number[];
}

function GTAnnotator() {
  const [entries, setEntries] = useState<GTEntry[]>([]);
  const [query, setQuery] = useState("");
  const [refAnswer, setRefAnswer] = useState("");
  const [docIdsRaw, setDocIdsRaw] = useState("");
  const [nextId, setNextId] = useState(1);

  function handleAdd() {
    if (!query.trim() || !refAnswer.trim()) return;
    const docIds = docIdsRaw
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => !isNaN(n));
    setEntries((prev) => [
      ...prev,
      { id: nextId, query: query.trim(), reference_answer: refAnswer.trim(), document_ids: docIds },
    ]);
    setNextId((n) => n + 1);
    setQuery("");
    setRefAnswer("");
    setDocIdsRaw("");
  }

  function handleDelete(id: number) {
    setEntries((prev) => prev.filter((e) => e.id !== id));
  }

  function handleExport() {
    const payload = entries.map(({ query, reference_answer, document_ids }) => ({
      query,
      reference_answer,
      document_ids,
    }));
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ground_truth.json";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-6">
      <p className="text-sm text-brand-700 leading-relaxed">
        Ground Truth 数据集是 RAG 评估的基础，用于计算{" "}
        <span className="font-mono text-accent-600">Context Precision</span>{" "}
        等需要参考答案的指标。实际生产中通过{" "}
        <code className="text-xs">scripts/</code> 脚本批量生成，这里演示手动标注流程。
      </p>

      {/* 标注表单 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-4">
        <h2 className="text-sm font-semibold text-brand-900">添加标注</h2>
        <div className="space-y-3">
          <div>
            <label className="block text-xs text-brand-500 mb-1">Query</label>
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="用户问题"
              className="w-full border border-brand-100 rounded-md px-3 py-2 text-sm text-brand-900 focus:outline-none focus:border-accent-500"
            />
          </div>
          <div>
            <label className="block text-xs text-brand-500 mb-1">Reference Answer</label>
            <textarea
              value={refAnswer}
              onChange={(e) => setRefAnswer(e.target.value)}
              placeholder="标准参考答案"
              rows={3}
              className="w-full border border-brand-100 rounded-md px-3 py-2 text-sm text-brand-900 focus:outline-none focus:border-accent-500 resize-y"
            />
          </div>
          <div>
            <label className="block text-xs text-brand-500 mb-1">
              Document IDs（逗号分隔，可留空）
            </label>
            <input
              type="text"
              value={docIdsRaw}
              onChange={(e) => setDocIdsRaw(e.target.value)}
              placeholder="1, 2, 3"
              className="w-full border border-brand-100 rounded-md px-3 py-2 text-sm text-brand-900 focus:outline-none focus:border-accent-500"
            />
          </div>
          <button
            onClick={handleAdd}
            disabled={!query.trim() || !refAnswer.trim()}
            className="px-4 py-2 bg-accent-500 hover:bg-accent-600 disabled:opacity-40 text-white text-sm font-medium rounded-md"
          >
            添加
          </button>
        </div>
      </div>

      {/* 标注列表 */}
      {entries.length > 0 && (
        <div className="bg-white border border-brand-100 rounded-lg p-5">
          <h2 className="text-sm font-semibold text-brand-900 mb-3">
            已标注（{entries.length} 条）
          </h2>
          <div className="space-y-2">
            {entries.map((e) => (
              <div
                key={e.id}
                className="flex items-start gap-3 py-2 border-b border-brand-100 last:border-0"
              >
                <div className="flex-1 min-w-0">
                  <div className="text-sm text-brand-900 truncate font-medium">
                    {e.query}
                  </div>
                  <div className="text-xs text-brand-500 mt-0.5 line-clamp-1">
                    {e.reference_answer.slice(0, 60)}
                    {e.reference_answer.length > 60 ? "…" : ""}
                  </div>
                  {e.document_ids.length > 0 && (
                    <div className="text-[11px] text-brand-500 mt-0.5">
                      doc_ids: {e.document_ids.join(", ")}
                    </div>
                  )}
                </div>
                <button
                  onClick={() => handleDelete(e.id)}
                  className="text-xs text-rose-500 hover:text-rose-700 flex-shrink-0"
                >
                  删除
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 导出 */}
      <div className="flex items-center gap-3">
        <button
          onClick={handleExport}
          disabled={entries.length === 0}
          className="px-4 py-2 bg-brand-900 hover:bg-brand-700 disabled:opacity-40 text-white text-sm font-medium rounded-md"
        >
          导出 JSON
        </button>
        {entries.length === 0 && (
          <span className="text-xs text-brand-500">至少添加一条标注后可导出</span>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------
// Tab 3: A/B 对比
// ------------------------------------------------------------

type RetrievalMode = "dense" | "bm25" | "hybrid";

const AB_MODES: RetrievalMode[] = ["dense", "bm25", "hybrid"];

function ConfigRow({
  label,
  config,
  onChange,
}: {
  label: string;
  config: { mode: RetrievalMode; top_k: number };
  onChange: (c: { mode: RetrievalMode; top_k: number }) => void;
}) {
  return (
    <div className="flex-1 space-y-2">
      <div className="text-xs font-semibold text-brand-700">{label}</div>
      <div className="flex gap-2">
        <select
          value={config.mode}
          onChange={(e) => onChange({ ...config, mode: e.target.value as RetrievalMode })}
          className="flex-1 border border-brand-100 rounded-md px-2 py-1.5 text-sm text-brand-900 focus:outline-none focus:border-accent-500"
        >
          {AB_MODES.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
        <input
          type="number"
          min={1}
          max={20}
          value={config.top_k}
          onChange={(e) => onChange({ ...config, top_k: parseInt(e.target.value, 10) || 5 })}
          className="w-20 border border-brand-100 rounded-md px-2 py-1.5 text-sm text-brand-900 focus:outline-none focus:border-accent-500"
        />
        <span className="text-xs text-brand-500 self-center">top_k</span>
      </div>
    </div>
  );
}

interface ABConfig {
  mode: RetrievalMode;
  top_k: number;
}

function ABTestPanel() {
  const [query, setQuery] = useState("");
  const [configA, setConfigA] = useState<ABConfig>({ mode: "dense", top_k: 5 });
  const [configB, setConfigB] = useState<ABConfig>({ mode: "hybrid", top_k: 5 });
  const [resultA, setResultA] = useState<SearchResponse | null>(null);
  const [resultB, setResultB] = useState<SearchResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleRun() {
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      const [a, b] = await Promise.all([
        api.ragSearch({ query: query.trim(), mode: configA.mode, top_k: configA.top_k }),
        api.ragSearch({ query: query.trim(), mode: configB.mode, top_k: configB.top_k }),
      ]);
      setResultA(a);
      setResultB(b);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "检索失败");
    } finally {
      setRunning(false);
    }
  }

  // 找出两边都命中的 chunk_id
  const sharedChunkIds = new Set<number>();
  if (resultA && resultB) {
    const idsA = new Set(resultA.results.map((r) => r.chunk_id));
    resultB.results.forEach((r) => {
      if (idsA.has(r.chunk_id)) sharedChunkIds.add(r.chunk_id);
    });
  }

  return (
    <div className="space-y-6">
      <p className="text-sm text-brand-700">
        对比两种检索策略（如 dense vs hybrid）在同一 query 下的结果差异，高亮共同命中的 chunk。
      </p>

      {/* 表单 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-4">
        <div>
          <label className="block text-xs text-brand-500 mb-1">Query（共享）</label>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="输入检索问题"
            className="w-full border border-brand-100 rounded-md px-3 py-2 text-sm text-brand-900 focus:outline-none focus:border-accent-500"
          />
        </div>
        <div className="flex gap-4">
          <ConfigRow label="策略 A" config={configA} onChange={setConfigA} />
          <ConfigRow label="策略 B" config={configB} onChange={setConfigB} />
        </div>
        <button
          onClick={handleRun}
          disabled={!query.trim() || running}
          className="px-4 py-2 bg-accent-500 hover:bg-accent-600 disabled:opacity-40 text-white text-sm font-medium rounded-md"
        >
          {running ? "运行中…" : "运行 A/B 对比"}
        </button>
        {error && <div className="text-sm text-rose-600">{error}</div>}
      </div>

      {/* 对比结果 */}
      {resultA && resultB && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <ResultColumn
            label={`策略 A · ${configA.mode} · top_k=${configA.top_k}`}
            result={resultA}
            sharedIds={sharedChunkIds}
          />
          <ResultColumn
            label={`策略 B · ${configB.mode} · top_k=${configB.top_k}`}
            result={resultB}
            sharedIds={sharedChunkIds}
          />
        </div>
      )}
    </div>
  );
}

function ResultColumn({
  label,
  result,
  sharedIds,
}: {
  label: string;
  result: SearchResponse;
  sharedIds: Set<number>;
}) {
  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-brand-900">{label}</h3>
        <div className="flex gap-3 text-[11px] text-brand-500">
          <span>共 {result.total} 条</span>
          <span>{result.elapsed_ms.toFixed(0)} ms</span>
        </div>
      </div>
      <div className="space-y-2">
        {result.results.slice(0, 3).map((item) => (
          <ResultItem key={item.chunk_id} item={item} shared={sharedIds.has(item.chunk_id)} />
        ))}
        {result.results.length === 0 && (
          <p className="text-sm text-brand-500">无结果</p>
        )}
      </div>
    </div>
  );
}

function ResultItem({ item, shared }: { item: SearchResultItem; shared: boolean }) {
  return (
    <div
      className={`rounded-md px-3 py-2 text-xs space-y-1 ${
        shared ? "bg-accent-500/10 border border-accent-500/30" : "bg-brand-50"
      }`}
    >
      <div className="flex items-center justify-between text-brand-500">
        <span>
          rank #{item.rank} · chunk {item.chunk_id}
          {shared && (
            <span className="ml-1.5 text-accent-600 font-medium">共同命中</span>
          )}
        </span>
        <span className="font-mono">{item.score.toFixed(3)}</span>
      </div>
      <p className="text-brand-700 leading-relaxed line-clamp-3">
        {item.content.slice(0, 100)}
        {item.content.length > 100 ? "…" : ""}
      </p>
    </div>
  );
}

// ------------------------------------------------------------
// Tab 4: 成本看板
// ------------------------------------------------------------

function CostBoard() {
  const [docs, setDocs] = useState<RagDocumentSummary[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res: RagDocumentList = await api.listDocuments(1, 100);
      setDocs(res.items);
      setTotal(res.total);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "加载文档列表失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) {
    return <div className="py-12 text-center text-brand-500 text-sm">加载中…</div>;
  }
  if (error) {
    return <div className="py-12 text-center text-rose-600 text-sm">{error}</div>;
  }

  // 按状态分组
  const statusCount: Record<string, number> = {};
  const mimeCount: Record<string, number> = {};
  let totalBytes = 0;

  for (const doc of docs) {
    statusCount[doc.status] = (statusCount[doc.status] ?? 0) + 1;
    mimeCount[doc.mime_type] = (mimeCount[doc.mime_type] ?? 0) + 1;
    totalBytes += doc.size_bytes;
  }

  const avgBytes = docs.length > 0 ? totalBytes / docs.length : 0;

  function fmtBytes(n: number): string {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1024 / 1024).toFixed(2)} MB`;
  }

  const statusBadgeColor: Record<string, string> = {
    ready: "bg-emerald-100 text-emerald-700",
    pending: "bg-amber-100 text-amber-700",
    failed: "bg-rose-100 text-rose-700",
  };

  return (
    <div className="space-y-6">
      {/* 总览卡 */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="总文档数"
          value={String(total ?? docs.length)}
          hint={total !== null && total > docs.length ? `本页展示 ${docs.length} 条` : undefined}
        />
        <StatCard
          label="Ready"
          value={String(statusCount["ready"] ?? 0)}
          hint="已完成 Embedding"
          tone={statusCount["ready"] > 0 ? "ok" : "idle"}
        />
        <StatCard
          label="Pending / Failed"
          value={`${statusCount["pending"] ?? 0} / ${statusCount["failed"] ?? 0}`}
          hint="处理中 / 失败"
          tone={(statusCount["failed"] ?? 0) > 0 ? "warn" : "idle"}
        />
        <StatCard
          label="平均文件大小"
          value={fmtBytes(avgBytes)}
          hint="基于已加载文档"
          tone="neutral"
        />
      </section>

      {/* 状态分布 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-3">
        <h2 className="text-sm font-semibold text-brand-900">状态分布</h2>
        <div className="flex flex-wrap gap-2">
          {Object.entries(statusCount).map(([status, count]) => (
            <span
              key={status}
              className={`px-2.5 py-1 rounded-full text-xs font-medium ${
                statusBadgeColor[status] ?? "bg-brand-100 text-brand-700"
              }`}
            >
              {status} · {count}
            </span>
          ))}
          {Object.keys(statusCount).length === 0 && (
            <span className="text-sm text-brand-500">暂无文档</span>
          )}
        </div>
      </div>

      {/* MIME 类型分布 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-3">
        <h2 className="text-sm font-semibold text-brand-900">文件类型分布</h2>
        <div className="space-y-1.5">
          {Object.entries(mimeCount)
            .sort((a, b) => b[1] - a[1])
            .map(([mime, count]) => {
              const pct = docs.length > 0 ? Math.round((count / docs.length) * 100) : 0;
              return (
                <div key={mime} className="flex items-center gap-3 text-xs">
                  <span className="w-48 truncate text-brand-700 font-mono">{mime}</span>
                  <div className="flex-1 h-2 bg-brand-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-accent-500 rounded-full"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="w-16 text-right text-brand-500">
                    {count} ({pct}%)
                  </span>
                </div>
              );
            })}
          {Object.keys(mimeCount).length === 0 && (
            <span className="text-sm text-brand-500">暂无数据</span>
          )}
        </div>
      </div>

      {/* 成本说明 */}
      <div className="px-4 py-3 bg-brand-50 border border-brand-100 rounded-lg text-sm text-brand-700 leading-relaxed">
        Ingestion 成本主要来自 <strong>Embedding API</strong> 调用（每 chunk 一次），详细 token
        消耗和调用次数见{" "}
        <span className="font-mono text-accent-600">Langfuse</span> 面板。
      </div>

      <button
        onClick={load}
        className="px-3 py-1.5 text-sm text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
      >
        刷新
      </button>
    </div>
  );
}
