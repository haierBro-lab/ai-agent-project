import { useCallback, useEffect, useState } from "react";
import type {
  SearchResponse,
  SearchResultItem,
  ChunkingStrategyInfo,
  ChunkingPreviewResponse,
  StrategyPreviewResult,
} from "../types";
import { api, ApiError } from "../api";

type ActiveTab = "search" | "compare";

export default function RagPlaygroundPage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("search");

  const tabBase =
    "px-4 py-2 text-sm font-medium rounded-t-md border-b-2 transition-colors";
  const tabActive = "border-accent-500 text-accent-600 bg-white";
  const tabIdle =
    "border-transparent text-brand-500 hover:text-brand-700 hover:border-brand-200";

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold text-brand-900">
          RAG 检索 Playground
        </h1>
        <p className="text-sm text-brand-500 mt-1">
          Day 34 交付：多路召回检索测试 + Chunking 策略对比
        </p>
      </div>

      <div className="border-b border-brand-100 flex gap-1">
        <button
          className={`${tabBase} ${activeTab === "search" ? tabActive : tabIdle}`}
          onClick={() => setActiveTab("search")}
        >
          检索 Playground
        </button>
        <button
          className={`${tabBase} ${activeTab === "compare" ? tabActive : tabIdle}`}
          onClick={() => setActiveTab("compare")}
        >
          策略对比
        </button>
      </div>

      {activeTab === "search" ? (
        <RetrievalPlayground />
      ) : (
        <StrategyCompareTable />
      )}
    </div>
  );
}

// ------------------------------------------------------------
// Tab 1: 检索 Playground
// ------------------------------------------------------------

function RetrievalPlayground() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"dense" | "bm25" | "hybrid">("hybrid");
  const [topK, setTopK] = useState(10);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);

  const handleSearch = useCallback(async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.ragSearch({ query: query.trim(), mode, top_k: topK });
      setResult(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "检索失败，请检查后端服务");
    } finally {
      setLoading(false);
    }
  }, [query, mode, topK]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Ctrl/Cmd+Enter 触发搜索
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      handleSearch();
    }
  };

  return (
    <div className="space-y-5">
      {/* 查询表单 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-4">
        <div>
          <label className="block text-xs font-medium text-brand-700 mb-1">
            查询语句
          </label>
          <textarea
            className="w-full min-h-[60px] px-3 py-2 text-sm border border-brand-100 rounded-md resize-y focus:outline-none focus:border-accent-500 text-brand-900 placeholder-brand-300"
            placeholder="输入检索 query，Ctrl+Enter 搜索..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
          />
        </div>

        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label className="block text-xs font-medium text-brand-700 mb-1">
              检索模式
            </label>
            <select
              className="px-3 py-1.5 text-sm border border-brand-100 rounded-md focus:outline-none focus:border-accent-500 text-brand-900 bg-white"
              value={mode}
              onChange={(e) =>
                setMode(e.target.value as "dense" | "bm25" | "hybrid")
              }
            >
              <option value="hybrid">hybrid（混合）</option>
              <option value="dense">dense（向量）</option>
              <option value="bm25">bm25（关键词）</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-brand-700 mb-1">
              Top K
            </label>
            <input
              type="number"
              min={1}
              max={50}
              className="w-20 px-3 py-1.5 text-sm border border-brand-100 rounded-md focus:outline-none focus:border-accent-500 text-brand-900"
              value={topK}
              onChange={(e) =>
                setTopK(Math.min(50, Math.max(1, Number(e.target.value))))
              }
            />
          </div>

          <button
            disabled={loading || !query.trim()}
            onClick={handleSearch}
            className="px-5 py-1.5 bg-accent-500 hover:bg-accent-600 disabled:opacity-40 text-white text-sm font-medium rounded-md transition-colors"
          >
            {loading ? "检索中..." : "搜索"}
          </button>
        </div>
      </div>

      {error && (
        <p className="text-rose-600 text-sm">{error}</p>
      )}

      {loading && (
        <div className="py-8 text-center text-brand-500 text-sm">
          <Spinner />
          <span className="ml-2">检索中...</span>
        </div>
      )}

      {!loading && result && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-sm text-brand-700">
              共 <strong>{result.total}</strong> 条结果 · 模式：
              <span className="font-mono text-brand-900">{result.mode}</span>
            </span>
            <span className="text-xs text-brand-500 font-mono">
              {result.elapsed_ms.toFixed(1)} ms
            </span>
          </div>

          {result.results.length === 0 ? (
            <p className="text-sm text-brand-500 py-4 text-center">
              没有检索到结果，换个 query 或检索模式试试
            </p>
          ) : (
            <div className="space-y-3">
              {result.results.map((item) => (
                <SearchResultCard key={`${item.chunk_id}-${item.retriever}`} item={item} />
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

function SearchResultCard({ item }: { item: SearchResultItem }) {
  const [expanded, setExpanded] = useState(false);
  const preview = item.content.slice(0, 200);
  const hasMore = item.content.length > 200;
  const scorePct = Math.min(100, item.score * 100);

  const retrieverColor =
    item.retriever === "dense"
      ? "bg-blue-50 text-blue-700 border-blue-100"
      : item.retriever === "bm25"
      ? "bg-amber-50 text-amber-700 border-amber-100"
      : "bg-brand-50 text-brand-700 border-brand-100";

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4 space-y-2">
      <div className="flex items-center gap-3">
        <span className="text-xs font-mono text-brand-500 w-8">
          #{item.rank}
        </span>
        <span
          className={`text-[11px] px-1.5 py-0.5 rounded border font-medium ${retrieverColor}`}
        >
          {item.retriever}
        </span>
        <div className="flex-1 h-2 bg-brand-100 rounded-full overflow-hidden">
          <div
            className="h-full bg-accent-500 transition-all"
            style={{ width: `${scorePct}%` }}
          />
        </div>
        <span className="text-xs font-mono text-brand-900 w-16 text-right">
          {item.score.toFixed(4)}
        </span>
      </div>

      <p className="text-[11px] text-brand-500 font-mono">
        doc_id: {item.document_id} · chunk_id: {item.chunk_id}
      </p>

      <p className="text-sm text-brand-700 leading-relaxed">
        {expanded ? item.content : preview}
        {hasMore && !expanded && "..."}
      </p>

      {hasMore && (
        <button
          className="text-xs text-accent-600 hover:text-accent-500"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? "收起" : "展开全文"}
        </button>
      )}
    </div>
  );
}

// ------------------------------------------------------------
// Tab 2: 策略对比
// ------------------------------------------------------------

function StrategyCompareTable() {
  const [text, setText] = useState("");
  const [strategies, setStrategies] = useState<ChunkingStrategyInfo[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(false);
  const [strategiesLoading, setStrategiesLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<StrategyPreviewResult[]>([]);

  // 加载策略列表
  useEffect(() => {
    (async () => {
      try {
        const list = await api.listChunkingStrategies();
        setStrategies(list);
        // 默认全选
        setSelected(new Set(list.map((s) => s.name)));
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : "加载策略列表失败");
      } finally {
        setStrategiesLoading(false);
      }
    })();
  }, []);

  const toggleStrategy = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
  };

  const handleCompare = useCallback(async () => {
    if (!text.trim() || selected.size === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res: ChunkingPreviewResponse = await api.previewChunking({
        text: text.trim(),
        strategies: Array.from(selected),
      });
      // 按 chunk_count 从小到大排序
      const sorted = [...res.results].sort((a, b) => a.chunk_count - b.chunk_count);
      setResults(sorted);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "对比切块失败");
    } finally {
      setLoading(false);
    }
  }, [text, selected]);

  return (
    <div className="space-y-5">
      {/* 输入区 */}
      <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-4">
        <div>
          <label className="block text-xs font-medium text-brand-700 mb-1">
            输入文本
          </label>
          <textarea
            className="w-full min-h-[120px] px-3 py-2 text-sm border border-brand-100 rounded-md resize-y focus:outline-none focus:border-accent-500 text-brand-900 placeholder-brand-300"
            placeholder="粘贴一段 markdown 或纯文本..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-brand-700 mb-2">
            切块策略
          </label>
          {strategiesLoading ? (
            <span className="text-sm text-brand-500">加载策略中...</span>
          ) : strategies.length === 0 ? (
            <span className="text-sm text-brand-500">暂无可用策略</span>
          ) : (
            <div className="flex flex-wrap gap-3">
              {strategies.map((s) => (
                <label
                  key={s.name}
                  className="flex items-center gap-1.5 cursor-pointer select-none"
                >
                  <input
                    type="checkbox"
                    checked={selected.has(s.name)}
                    onChange={() => toggleStrategy(s.name)}
                    className="accent-accent-500"
                  />
                  <span className="text-sm text-brand-700">{s.label}</span>
                  <span className="text-[11px] text-brand-500 hidden md:inline">
                    ({s.name})
                  </span>
                </label>
              ))}
            </div>
          )}
        </div>

        <button
          disabled={loading || !text.trim() || selected.size === 0}
          onClick={handleCompare}
          className="px-5 py-1.5 bg-accent-500 hover:bg-accent-600 disabled:opacity-40 text-white text-sm font-medium rounded-md transition-colors"
        >
          {loading ? "对比中..." : "对比切块"}
        </button>
      </div>

      {error && <p className="text-rose-600 text-sm">{error}</p>}

      {loading && (
        <div className="py-8 text-center text-brand-500 text-sm">
          <Spinner />
          <span className="ml-2">切块对比中...</span>
        </div>
      )}

      {!loading && results.length > 0 && (
        <section className="space-y-4">
          <p className="text-xs text-brand-500">
            已按 chunk 数从小到大排列（chunk 少 = 切块更粗）
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {results.map((r) => (
              <StrategyCard key={r.strategy} result={r} />
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

function StrategyCard({ result }: { result: StrategyPreviewResult }) {
  if (result.error) {
    return (
      <div className="bg-white border border-rose-100 rounded-lg p-4">
        <h3 className="text-sm font-semibold text-brand-900 mb-1">
          {result.strategy}
        </h3>
        <p className="text-xs text-rose-600">{result.error}</p>
      </div>
    );
  }

  const preview = result.chunks.slice(0, 3);

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-4 space-y-3">
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-brand-900">
          {result.strategy}
        </h3>
        <span className="text-xs text-brand-500 whitespace-nowrap">
          {result.chunk_count} chunks
        </span>
      </div>

      <dl className="grid grid-cols-3 gap-2 text-[11px]">
        <div>
          <dt className="text-brand-500">avg_chars</dt>
          <dd className="font-mono text-brand-900">{result.avg_chars.toFixed(0)}</dd>
        </div>
        <div>
          <dt className="text-brand-500">avg_tokens</dt>
          <dd className="font-mono text-brand-900">
            {result.avg_tokens !== null ? result.avg_tokens.toFixed(0) : "N/A"}
          </dd>
        </div>
        <div>
          <dt className="text-brand-500">total_chars</dt>
          <dd className="font-mono text-brand-900">{result.total_chars}</dd>
        </div>
      </dl>

      {preview.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-[11px] text-brand-500 font-medium">前 3 个 chunk 摘要</p>
          {preview.map((chunk) => (
            <div
              key={chunk.chunk_index}
              className="px-3 py-2 bg-brand-50 rounded text-xs text-brand-700 leading-relaxed"
            >
              <span className="text-[10px] text-brand-400 mr-1">
                [{chunk.chunk_index}]
              </span>
              {chunk.content.slice(0, 100)}
              {chunk.content.length > 100 && "..."}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------
// 共用：loading spinner
// ------------------------------------------------------------

function Spinner() {
  return (
    <span className="inline-block w-4 h-4 border-2 border-brand-200 border-t-accent-500 rounded-full animate-spin align-middle" />
  );
}
