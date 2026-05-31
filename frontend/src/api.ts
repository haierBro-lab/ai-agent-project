// API 封装 — 极简：fetch + 类型标注，不引 axios
// 走 Vite 代理，前端请求 `/api/...` 会被转发到 http://localhost:8000
// 生产部署时如果前后端同源，无需修改；如果跨域，需在 axios baseURL 或 nginx 层统一

import type {
  TaskResponse,
  TaskDetail,
  TaskCreateRequest,
  RunResult,
  ApproveResult,
  ApproveRequest,
  OpsHealth,
  OpsHealthResponse,
  EvalSummary,
  CostSummary,
  AgentMemory,
  AgentMemoryCreateRequest,
  AgentMemoryUpdateRequest,
  RagDocumentDetail,
  RagDocumentList,
  RagDocumentUploadResponse,
  RagChunkSummary,
  RagIngestionJobInfo,
  ChunkingStrategyInfo,
  ChunkingPreviewResponse,
  SearchResponse,
  QueryTransformResponse,
  RerankResponse,
  RagGenerateResponse,
} from "./types";
import { normalizeOpsHealth } from "./opsHealth";

class ApiError extends Error {
  status: number;
  detail: string;
  constructor(status: number, detail: string) {
    super(`[${status}] ${detail}`);
    this.status = status;
    this.detail = detail;
  }
}

// 统一的 fetch 封装：自动解 JSON、处理 FastAPI 的 {detail: "..."} 错误体
async function request<T>(
  path: string,
  init: RequestInit = {}
): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...init.headers },
    ...init,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body?.detail ?? JSON.stringify(body);
    } catch {
      // ignore
    }
    throw new ApiError(res.status, detail);
  }
  // 204 No Content
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

// ------------------------------------------------------------
// Task CRUD
// ------------------------------------------------------------

export const api = {
  // 健康检查
  async health(): Promise<{ status: string; app: string; version: string }> {
    return request("/");
  },

  // 创建任务
  async createTask(req: TaskCreateRequest): Promise<TaskResponse> {
    return request("/api/tasks", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  // 任务列表
  async listTasks(skip = 0, limit = 20): Promise<TaskResponse[]> {
    return request(`/api/tasks?skip=${skip}&limit=${limit}`);
  },

  // 任务详情
  async getTask(id: number): Promise<TaskDetail> {
    return request(`/api/tasks/${id}`);
  },

  // 启动 Agent 工作流（阻塞到 approve_gate）
  async runTask(id: number): Promise<RunResult> {
    return request(`/api/tasks/${id}/run`, {
      method: "POST",
      body: JSON.stringify({}),
    });
  },

  // 人工审批
  async approveTask(id: number, req: ApproveRequest): Promise<ApproveResult> {
    return request(`/api/tasks/${id}/approve`, {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  // 长期记忆
  async listMemories(params: { platform?: string; enabled?: boolean } = {}): Promise<AgentMemory[]> {
    const search = new URLSearchParams();
    if (params.platform) search.set("platform", params.platform);
    if (params.enabled !== undefined) search.set("enabled", String(params.enabled));
    const suffix = search.toString() ? `?${search.toString()}` : "";
    return request(`/api/memories${suffix}`);
  },

  async createMemory(req: AgentMemoryCreateRequest): Promise<AgentMemory> {
    return request("/api/memories", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async updateMemory(id: number, req: AgentMemoryUpdateRequest): Promise<AgentMemory> {
    return request(`/api/memories/${id}`, {
      method: "PATCH",
      body: JSON.stringify(req),
    });
  },

  async deleteMemory(id: number): Promise<void> {
    return request(`/api/memories/${id}`, {
      method: "DELETE",
    });
  },

  // 运维快照
  async opsHealth(): Promise<OpsHealth> {
    const response = await request<OpsHealthResponse>("/api/ops/health");
    return normalizeOpsHealth(response);
  },

  // Day 19：评估面板（Ragas 聚合 + 最近 quality_score）
  async evalSummary(): Promise<EvalSummary> {
    return request("/api/analytics/eval");
  },

  // Day 19：成本/运行看板（agent_runs 聚合 + 状态分布）
  async costSummary(): Promise<CostSummary> {
    return request("/api/analytics/cost");
  },

  // ------------------------------------------------------------
  // Day 22-33：RAG 文档管理
  // ------------------------------------------------------------

  async uploadDocument(
    file: File,
    title?: string,
    ownerId?: string
  ): Promise<RagDocumentUploadResponse> {
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    if (ownerId) form.append("owner_id", ownerId);
    const res = await fetch("/api/rag/documents", {
      method: "POST",
      body: form,
      // 不设 Content-Type，让浏览器自动加 boundary
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body?.detail ?? JSON.stringify(body);
      } catch { /* empty */ }
      throw new ApiError(res.status, detail);
    }
    return res.json();
  },

  async listDocuments(
    page = 1,
    size = 20,
    status?: string
  ): Promise<RagDocumentList> {
    const params = new URLSearchParams({ page: String(page), size: String(size) });
    if (status) params.set("status", status);
    return request(`/api/rag/documents?${params}`);
  },

  async getDocument(id: number): Promise<RagDocumentDetail> {
    return request(`/api/rag/documents/${id}`);
  },

  async deleteDocument(id: number): Promise<void> {
    return request(`/api/rag/documents/${id}`, { method: "DELETE" });
  },

  async listDocumentChunks(
    docId: number,
    page = 1,
    size = 50
  ): Promise<RagChunkSummary[]> {
    return request(`/api/rag/documents/${docId}/chunks?page=${page}&size=${size}`);
  },

  async getJob(jobId: number): Promise<RagIngestionJobInfo> {
    return request(`/api/rag/jobs/${jobId}`);
  },

  // Day 23：Chunking 策略
  async listChunkingStrategies(): Promise<ChunkingStrategyInfo[]> {
    return request("/api/rag/chunking/strategies");
  },

  async previewChunking(payload: {
    text?: string;
    document_id?: number;
    strategies?: string[];
    options_per_strategy?: Record<string, Record<string, unknown>>;
  }): Promise<ChunkingPreviewResponse> {
    return request("/api/rag/chunking/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // Day 24：多路召回
  async ragSearch(payload: {
    query: string;
    mode?: string;
    top_k?: number;
    document_ids?: number[];
    expand_parent?: boolean;
  }): Promise<SearchResponse> {
    return request("/api/rag/search", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // Day 25：Query 变换
  async queryTransform(payload: {
    query: string;
    transform?: string;
    n_variants?: number;
  }): Promise<QueryTransformResponse> {
    return request("/api/rag/query-transform", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // Day 26：Reranker
  async rerank(payload: {
    query: string;
    chunk_ids: number[];
    top_k?: number;
  }): Promise<RerankResponse> {
    return request("/api/rag/rerank", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // Day 30：Generation
  async ragGenerate(payload: {
    query: string;
    chunk_ids?: number[];
    top_k?: number;
    max_context_tokens?: number;
    use_llm_compression?: boolean;
    check_faithfulness?: boolean;
    model?: string;
  }): Promise<RagGenerateResponse> {
    return request("/api/rag/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // 支持的 MIME 类型
  async ragSupportedMimes(): Promise<string[]> {
    return request("/api/rag/supported-mimes");
  },
};

export { ApiError };

// ------------------------------------------------------------
// SSE 辅助
// ------------------------------------------------------------

// Day 33：Job 进度 SSE
export function createJobProgressStream(jobId: number): EventSource {
  return new EventSource(`/api/rag/jobs/${jobId}/stream`);
}

export type SseEventMap = {
  status: "status";
  token: "token";
  review: "review";
  interrupt: "interrupt";
  done: "done";
  error: "error";
};

// 建立 SSE 连接的简易工厂：让调用方按需挂 addEventListener
// 注意：浏览器 EventSource 只支持 GET，不能传 body/自定义 header
export function createTaskStream(taskId: number): EventSource {
  return new EventSource(`/api/tasks/${taskId}/stream`);
}

export type StreamHandlers = Partial<{
  status: (data: unknown) => void;
  token: (data: unknown) => void;
  review: (data: unknown) => void;
  interrupt: (data: unknown) => void;
  done: (data: unknown) => void;
  error: (data: unknown) => void;
}>;

export async function streamApproval(
  taskId: number,
  req: ApproveRequest,
  handlers: StreamHandlers
): Promise<void> {
  const res = await fetch(`/api/tasks/${taskId}/approve/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body?.detail ?? JSON.stringify(body);
    } catch {
      // ignore
    }
    throw new ApiError(res.status, detail);
  }
  if (!res.body) return;

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatchSseBlock(raw, handlers);
      boundary = buffer.indexOf("\n\n");
    }
  }

  if (buffer.trim()) {
    dispatchSseBlock(buffer, handlers);
  }
}

function dispatchSseBlock(raw: string, handlers: StreamHandlers) {
  const lines = raw.split(/\r?\n/);
  const eventLine = lines.find((line) => line.startsWith("event:"));
  const dataLine = lines.find((line) => line.startsWith("data:"));
  const eventName = eventLine?.slice("event:".length).trim() as
    | keyof StreamHandlers
    | undefined;
  if (!eventName || !dataLine) return;
  const dataText = dataLine.slice("data:".length).trim();
  const parsed = dataText ? JSON.parse(dataText) : {};
  handlers[eventName]?.(parsed);
}
