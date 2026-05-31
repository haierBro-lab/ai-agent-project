import { useCallback, useEffect, useRef, useState } from "react";
import type {
  RagDocumentSummary,
  RagChunkSummary,
  RagIngestionJobInfo,
} from "../types";
import { api, ApiError, createJobProgressStream } from "../api";

// ------------------------------------------------------------
// 辅助
// ------------------------------------------------------------

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

type DocStatus =
  | "pending"
  | "parsing"
  | "chunking"
  | "embedding"
  | "ready"
  | "failed"
  | "superseded";

const STATUS_OPTIONS: { value: string; label: string }[] = [
  { value: "", label: "全部" },
  { value: "pending", label: "Pending" },
  { value: "parsing", label: "Parsing" },
  { value: "chunking", label: "Chunking" },
  { value: "embedding", label: "Embedding" },
  { value: "ready", label: "Ready" },
  { value: "failed", label: "Failed" },
  { value: "superseded", label: "Superseded" },
];

const ACCEPTED_MIME =
  ".pdf,.docx,.md,.html,.htm,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/markdown,text/html,text/plain";

// ------------------------------------------------------------
// DocStatusBadge
// ------------------------------------------------------------

function DocStatusBadge({ status }: { status: string }) {
  const cls =
    status === "ready"
      ? "bg-emerald-100 text-emerald-700"
      : status === "failed"
      ? "bg-rose-100 text-rose-700"
      : status === "superseded"
      ? "bg-brand-100 text-brand-500"
      : "bg-amber-100 text-amber-700";

  return (
    <span className={`inline-block px-2 py-0.5 rounded text-[11px] font-medium ${cls}`}>
      {status}
    </span>
  );
}

// ------------------------------------------------------------
// ChunkExplorer
// ------------------------------------------------------------

function ChunkExplorer({
  doc,
  onClose,
}: {
  doc: RagDocumentSummary;
  onClose: () => void;
}) {
  const [chunks, setChunks] = useState<RagChunkSummary[]>([]);
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());

  const PAGE_SIZE = 20;

  const loadChunks = useCallback(
    async (p: number) => {
      setLoading(true);
      setError(null);
      try {
        const data = await api.listDocumentChunks(doc.id, p, PAGE_SIZE);
        setChunks(data);
        setHasMore(data.length === PAGE_SIZE);
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : "加载 Chunk 失败");
      } finally {
        setLoading(false);
      }
    },
    [doc.id]
  );

  useEffect(() => {
    setPage(1);
    setExpanded(new Set());
    loadChunks(1);
  }, [loadChunks]);

  function toggleExpand(id: number) {
    setExpanded((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  function goPage(p: number) {
    setPage(p);
    loadChunks(p);
  }

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-5 mt-4">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold text-brand-900">
            Chunks — {doc.title ?? doc.source_uri}
          </h2>
          <p className="text-[11px] text-brand-500 mt-0.5">
            共 {doc.chunk_count} 个 chunk，当前第 {page} 页
          </p>
        </div>
        <button
          onClick={onClose}
          className="text-brand-500 hover:text-brand-900 text-sm px-2 py-1"
        >
          关闭
        </button>
      </div>

      {loading && (
        <p className="text-brand-500 text-sm py-4 text-center">加载中...</p>
      )}
      {error && (
        <p className="text-rose-600 text-sm py-4 text-center">{error}</p>
      )}

      {!loading && !error && chunks.length === 0 && (
        <p className="text-brand-500 text-sm py-4 text-center">暂无 Chunk</p>
      )}

      <div className="space-y-2">
        {chunks.map((chunk) => {
          const isExpanded = expanded.has(chunk.id);
          const preview = chunk.content.slice(0, 200);
          const needsToggle = chunk.content.length > 200;
          return (
            <div
              key={chunk.id}
              className="border border-brand-100 rounded-md p-3"
            >
              <div className="flex items-center gap-3 mb-1.5">
                <span className="text-[11px] font-mono text-brand-500 w-14 flex-shrink-0">
                  #{chunk.chunk_index}
                </span>
                {chunk.token_count !== null && (
                  <span className="text-[11px] text-brand-500">
                    {chunk.token_count} tokens
                  </span>
                )}
              </div>
              <p className="text-xs text-brand-700 leading-relaxed whitespace-pre-wrap break-words">
                {isExpanded ? chunk.content : preview}
                {!isExpanded && needsToggle && "..."}
              </p>
              {needsToggle && (
                <button
                  onClick={() => toggleExpand(chunk.id)}
                  className="mt-1.5 text-[11px] text-accent-500 hover:text-accent-600"
                >
                  {isExpanded ? "收起" : "展开"}
                </button>
              )}
            </div>
          );
        })}
      </div>

      {(page > 1 || hasMore) && (
        <div className="flex items-center gap-3 mt-4 justify-end">
          <button
            disabled={page <= 1}
            onClick={() => goPage(page - 1)}
            className="px-3 py-1 text-sm border border-brand-100 rounded-md text-brand-700 disabled:opacity-40 hover:border-accent-500"
          >
            上一页
          </button>
          <span className="text-xs text-brand-500">第 {page} 页</span>
          <button
            disabled={!hasMore}
            onClick={() => goPage(page + 1)}
            className="px-3 py-1 text-sm border border-brand-100 rounded-md text-brand-700 disabled:opacity-40 hover:border-accent-500"
          >
            下一页
          </button>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------
// UploadSection
// ------------------------------------------------------------

interface JobProgress {
  stage: string;
  progress: number;
  processed_chunks: number;
  total_chunks: number | null;
  error: string | null;
  done: boolean;
}

function UploadSection({ onUploaded }: { onUploaded: () => void }) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<JobProgress | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const esRef = useRef<EventSource | null>(null);

  function cleanup() {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
  }

  useEffect(() => () => cleanup(), []);

  async function handleFile(file: File) {
    setUploadError(null);
    setJobProgress(null);
    setUploading(true);
    cleanup();

    try {
      const resp = await api.uploadDocument(file, file.name);
      setUploading(false);

      // SSE 连接跟踪 job 进度
      const es = createJobProgressStream(resp.job_id);
      esRef.current = es;

      function applyJobInfo(info: RagIngestionJobInfo) {
        setJobProgress({
          stage: info.stage,
          progress: info.progress,
          processed_chunks: info.processed_chunks,
          total_chunks: info.total_chunks,
          error: info.error,
          done: !!info.finished_at,
        });
        if (info.finished_at) {
          cleanup();
          if (!info.error) onUploaded();
        }
      }

      // 后端可能推 "progress" 事件或直接 message 事件
      es.addEventListener("progress", (e) => {
        try {
          applyJobInfo(JSON.parse((e as MessageEvent).data));
        } catch { /* ignore */ }
      });

      es.onmessage = (e) => {
        try {
          applyJobInfo(JSON.parse(e.data));
        } catch { /* ignore */ }
      };

      es.onerror = () => {
        cleanup();
        // EventSource 断开后轮询一次拿最终状态
        api.getJob(resp.job_id).then((info) => applyJobInfo(info)).catch(() => {
          setJobProgress((prev) =>
            prev ? { ...prev, done: true } : null
          );
        });
      };
    } catch (err) {
      setUploading(false);
      setUploadError(err instanceof ApiError ? err.detail : "上传失败");
    }
  }

  function onInputChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    // 重置 input 使同一文件可再次选择
    e.target.value = "";
  }

  function onDrop(e: React.DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }

  const progressPct = jobProgress ? Math.round(jobProgress.progress * 100) : 0;

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-5">
      <h2 className="text-sm font-semibold text-brand-900 mb-3">上传文档</h2>

      {/* 拖拽区域 */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
          dragging
            ? "border-accent-500 bg-accent-500/5"
            : "border-brand-100 hover:border-accent-500"
        }`}
      >
        <p className="text-sm text-brand-700">
          拖拽文件到此处，或{" "}
          <span className="text-accent-500 underline underline-offset-2">点击选择</span>
        </p>
        <p className="text-[11px] text-brand-500 mt-1">
          支持 PDF / DOCX / MD / HTML / TXT
        </p>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_MIME}
          className="hidden"
          onChange={onInputChange}
        />
      </div>

      {/* 上传中 */}
      {uploading && (
        <p className="text-brand-500 text-sm mt-3">上传中...</p>
      )}

      {/* 进度 */}
      {jobProgress && (
        <div className="mt-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-brand-700">
            <span className="capitalize">{jobProgress.stage}</span>
            <span>{progressPct}%</span>
          </div>
          <div className="w-full h-2 bg-brand-100 rounded-full overflow-hidden">
            <div
              className={`h-full transition-all ${
                jobProgress.error ? "bg-rose-500" : "bg-accent-500"
              }`}
              style={{ width: `${progressPct}%` }}
            />
          </div>
          {jobProgress.total_chunks !== null && (
            <p className="text-[11px] text-brand-500">
              {jobProgress.processed_chunks} / {jobProgress.total_chunks} chunks
            </p>
          )}
          {jobProgress.error && (
            <p className="text-rose-600 text-xs">{jobProgress.error}</p>
          )}
          {jobProgress.done && !jobProgress.error && (
            <p className="text-emerald-600 text-xs">处理完成</p>
          )}
        </div>
      )}

      {uploadError && (
        <p className="text-rose-600 text-sm mt-3">{uploadError}</p>
      )}
    </div>
  );
}

// ------------------------------------------------------------
// RagDocumentPage（主组件）
// ------------------------------------------------------------

export default function RagDocumentPage() {
  const [docs, setDocs] = useState<RagDocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<RagDocumentSummary | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);

  const PAGE_SIZE = 20;

  const loadDocs = useCallback(
    async (p: number, status: string) => {
      setLoading(true);
      setError(null);
      try {
        const data = await api.listDocuments(p, PAGE_SIZE, status || undefined);
        setDocs(data.items);
        setTotal(data.total);
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : "加载文档列表失败");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    loadDocs(page, statusFilter);
  }, [loadDocs, page, statusFilter]);

  function handleStatusChange(v: string) {
    setStatusFilter(v);
    setPage(1);
    setSelectedDoc(null);
  }

  function handlePageChange(p: number) {
    setPage(p);
    setSelectedDoc(null);
  }

  async function handleDelete(doc: RagDocumentSummary) {
    if (!window.confirm(`确认删除文档「${doc.title ?? doc.source_uri}」？`)) return;
    setDeletingId(doc.id);
    try {
      await api.deleteDocument(doc.id);
      if (selectedDoc?.id === doc.id) setSelectedDoc(null);
      await loadDocs(page, statusFilter);
    } catch (err) {
      alert(err instanceof ApiError ? err.detail : "删除失败");
    } finally {
      setDeletingId(null);
    }
  }

  const totalPages = Math.ceil(total / PAGE_SIZE);

  return (
    <div className="space-y-6">
      {/* 页头 */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-brand-900">RAG 文档管理</h1>
          <p className="text-sm text-brand-500 mt-1">
            Day 33 · 上传文档、追踪 ingestion 进度、浏览 Chunks
          </p>
        </div>
        <button
          onClick={() => loadDocs(page, statusFilter)}
          className="px-3 py-1.5 text-sm text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
        >
          刷新
        </button>
      </div>

      {/* 上传区 */}
      <UploadSection onUploaded={() => loadDocs(1, statusFilter)} />

      {/* 文档列表 */}
      <div className="bg-white border border-brand-100 rounded-lg">
        {/* 工具栏 */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-brand-100">
          <h2 className="text-sm font-semibold text-brand-900">
            文档列表{total > 0 && <span className="ml-1.5 text-brand-500 font-normal">({total})</span>}
          </h2>
          <select
            value={statusFilter}
            onChange={(e) => handleStatusChange(e.target.value)}
            className="text-sm border border-brand-100 rounded-md px-2 py-1 text-brand-700 focus:outline-none focus:border-accent-500"
          >
            {STATUS_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>

        {/* 加载/错误 */}
        {loading && (
          <p className="text-brand-500 text-sm py-8 text-center">加载中...</p>
        )}
        {!loading && error && (
          <p className="text-rose-600 text-sm py-8 text-center">{error}</p>
        )}
        {!loading && !error && docs.length === 0 && (
          <p className="text-brand-500 text-sm py-8 text-center">暂无文档</p>
        )}

        {/* 表格 */}
        {!loading && docs.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-brand-100 text-[11px] text-brand-500 uppercase tracking-wide">
                  <th className="px-5 py-2.5 text-left font-medium">标题 / 路径</th>
                  <th className="px-3 py-2.5 text-left font-medium">状态</th>
                  <th className="px-3 py-2.5 text-right font-medium">Chunks</th>
                  <th className="px-3 py-2.5 text-right font-medium">大小</th>
                  <th className="px-3 py-2.5 text-right font-medium">创建时间</th>
                  <th className="px-3 py-2.5 text-center font-medium">操作</th>
                </tr>
              </thead>
              <tbody>
                {docs.map((doc) => {
                  const isSelected = selectedDoc?.id === doc.id;
                  return (
                    <tr
                      key={doc.id}
                      onClick={() =>
                        setSelectedDoc(isSelected ? null : doc)
                      }
                      className={`border-b border-brand-100 last:border-0 cursor-pointer transition-colors ${
                        isSelected
                          ? "bg-brand-50"
                          : "hover:bg-brand-50/50"
                      }`}
                    >
                      <td className="px-5 py-3">
                        <div className="font-medium text-brand-900 truncate max-w-xs">
                          {doc.title ?? "—"}
                        </div>
                        <div className="text-[11px] text-brand-500 truncate max-w-xs">
                          {doc.source_uri}
                        </div>
                      </td>
                      <td className="px-3 py-3">
                        <DocStatusBadge status={doc.status as DocStatus} />
                      </td>
                      <td className="px-3 py-3 text-right font-mono text-brand-700">
                        {doc.chunk_count}
                      </td>
                      <td className="px-3 py-3 text-right text-brand-500">
                        {formatBytes(doc.size_bytes)}
                      </td>
                      <td className="px-3 py-3 text-right text-brand-500 whitespace-nowrap">
                        {formatDate(doc.created_at)}
                      </td>
                      <td
                        className="px-3 py-3 text-center"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          disabled={deletingId === doc.id}
                          onClick={() => handleDelete(doc)}
                          className="text-[11px] text-rose-500 hover:text-rose-700 disabled:opacity-40 px-2 py-1 border border-rose-200 rounded hover:border-rose-400 transition-colors"
                        >
                          {deletingId === doc.id ? "删除中" : "删除"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* 分页 */}
        {totalPages > 1 && (
          <div className="flex items-center justify-end gap-3 px-5 py-3 border-t border-brand-100">
            <button
              disabled={page <= 1}
              onClick={() => handlePageChange(page - 1)}
              className="px-3 py-1 text-sm border border-brand-100 rounded-md text-brand-700 disabled:opacity-40 hover:border-accent-500"
            >
              上一页
            </button>
            <span className="text-xs text-brand-500">
              {page} / {totalPages}
            </span>
            <button
              disabled={page >= totalPages}
              onClick={() => handlePageChange(page + 1)}
              className="px-3 py-1 text-sm border border-brand-100 rounded-md text-brand-700 disabled:opacity-40 hover:border-accent-500"
            >
              下一页
            </button>
          </div>
        )}
      </div>

      {/* Chunk 浏览器（选中文档后展示） */}
      {selectedDoc && (
        <ChunkExplorer
          doc={selectedDoc}
          onClose={() => setSelectedDoc(null)}
        />
      )}
    </div>
  );
}
