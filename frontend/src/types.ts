// 后端契约 TypeScript 类型
// 严格对齐 app/schemas.py 和 app/models.py
// 目的：前端 fetch 拿到的 JSON 能直接标注类型，编辑器补全 + 编译期校验

// ------------------------------------------------------------
// 枚举：对齐后端
// ------------------------------------------------------------

// TaskStatus（app/models.py）
export type TaskStatus =
  | "pending"
  | "researching"
  | "writing"
  | "reviewing"
  | "awaiting_approval"
  | "approved"
  | "rejected"
  | "failed";

// NextAction（app/schemas.py）— type-safe 驱动前端 UI
export type NextAction =
  | "needs_human_approval"
  | "approved"
  | "rejected"
  | "running";

// 平台
export type Platform = "wechat" | "xiaohongshu" | "zhihu" | "weibo";

// ------------------------------------------------------------
// 响应模型
// ------------------------------------------------------------

export interface TaskResponse {
  id: number;
  topic: string;
  platform: string;
  requirements: string | null;
  use_web_search: boolean;
  use_knowledge_search: boolean;
  status: TaskStatus;
  created_at: string; // ISO 字符串
  updated_at: string;
}

export interface ArticleResponse {
  id: number;
  research_data: string | null;
  draft: string | null;
  final_content: string | null;
  review_score: number | null;
  review_feedback: string | null;
  revision_count: number;
}

export interface AgentRunResponse {
  id: number;
  agent_name: string;
  input_summary: string | null;
  output_summary: string | null;
  duration_ms: number | null;
  started_at: string;
}

export interface TaskDetail extends TaskResponse {
  article: ArticleResponse | null;
  agent_runs: AgentRunResponse[];
}

// ------------------------------------------------------------
// Day 15: HITL 响应
// ------------------------------------------------------------

export interface InterruptPayload {
  task_id: number;
  topic: string;
  platform: string;
  draft: string;
  review_score: number;
  review_feedback: string;
  revision_count: number;
}

export interface RunResult {
  task: TaskDetail;
  next_action: NextAction;
  interrupt: InterruptPayload | null;
}

export interface ApproveResult {
  task: TaskDetail;
  next_action: NextAction;
  interrupt: InterruptPayload | null;
}

// ------------------------------------------------------------
// 请求模型
// ------------------------------------------------------------

export interface TaskCreateRequest {
  topic: string;
  platform: Platform;
  requirements?: string;
  use_web_search?: boolean;
  use_knowledge_search?: boolean;
}

export interface ApproveRequest {
  approved: boolean;
  feedback?: string;
  save_to_memory?: boolean;
}

// ------------------------------------------------------------
// 长期记忆
// ------------------------------------------------------------

export type AgentMemoryKind = "style_tone" | "avoid" | "feedback_rule";
export type AgentMemorySource = "seed" | "manual" | "human_feedback";

export interface AgentMemory {
  id: number;
  platform: string;
  kind: AgentMemoryKind;
  content: string;
  source: AgentMemorySource;
  task_id: number | null;
  enabled: boolean;
  synced_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface AgentMemoryCreateRequest {
  platform: Platform;
  kind: AgentMemoryKind;
  content: string;
  source?: AgentMemorySource;
  task_id?: number | null;
  enabled?: boolean;
}

export interface AgentMemoryUpdateRequest {
  platform?: Platform;
  kind?: AgentMemoryKind;
  content?: string;
  enabled?: boolean;
}

// ------------------------------------------------------------
// SSE 事件（app/api/agents.py#event_stream）
// ------------------------------------------------------------

export interface SseStatusEvent {
  agent: string;
  message: string;
}

export interface SseTokenEvent {
  agent: string;
  content: string;
}

export interface SseReviewEvent {
  score: number;
  revision_count: number;
  passed: boolean;
  message: string;
}

export interface SseInterruptEvent extends Partial<InterruptPayload> {
  message?: string;
}

export interface SseDoneEvent {
  message: string;
  next_action: NextAction;
  review_score: number;
  revision_count: number;
}

export interface SseErrorEvent {
  message: string;
}

// ------------------------------------------------------------
// 运维快照（/api/ops/health）
// ------------------------------------------------------------

export interface BreakerSnapshot {
  state: "CLOSED" | "OPEN" | "HALF_OPEN";
  failure_count: number;
  last_failure_at: number | null;
  opened_at: number | null;
}

export interface BreakerApiSnapshot {
  name: string;
  state: "closed" | "open" | "half_open";
  consecutive_failures: number;
  threshold: number;
  opened_at: number | null;
}

export interface OpsHealthResponse {
  llm: BreakerApiSnapshot;
  mcp: BreakerApiSnapshot;
  task_semaphore_locked: boolean;
  max_concurrent_tasks: number;
}

export interface OpsHealth {
  llm_breaker: BreakerSnapshot;
  mcp_breaker: BreakerSnapshot;
  task_semaphore: {
    max: number;
    locked: boolean;
    available?: number;
  };
}

// ------------------------------------------------------------
// Day 19：评估面板 + 成本看板（/api/analytics/*）
// ------------------------------------------------------------

export interface EvalMetricStats {
  mean: number | null;
  min: number | null;
  max: number | null;
  valid_count: number;
  nan_count: number;
  valid_rate: number;
}

export interface EvalSampleRow {
  task_id: number | null;
  faithfulness: number | null;
  response_relevancy: number | null;
  llm_context_precision_with_reference: number | null;
}

export interface AgentQualitySlice {
  task_id: number;
  agent_name: string;
  quality_score: number | null;
  started_at: string;
}

export interface EvalSummary {
  report_exists: boolean;
  dataset_size: number;
  aggregates: Record<string, EvalMetricStats>;
  rows: EvalSampleRow[];
  recent_quality_scores: AgentQualitySlice[];
  langfuse_host: string | null;
}

export interface AgentCostBreakdown {
  agent_name: string;
  total_runs: number;
  success_runs: number;
  failed_runs: number;
  degraded_runs: number;
  retried_runs: number;
  avg_duration_ms: number | null;
  p95_duration_ms: number | null;
  total_duration_ms: number;
}

export interface StatusBreakdown {
  status: string;
  count: number;
}

export interface CostSummary {
  total_tasks: number;
  total_agent_runs: number;
  overall_success_rate: number;
  avg_task_duration_ms: number | null;
  agents: AgentCostBreakdown[];
  status_breakdown: StatusBreakdown[];
  langfuse_host: string | null;
}

// ------------------------------------------------------------
// Day 22-36：RAG 模块（文档 / Chunk / Job / 检索 / 生成）
// ------------------------------------------------------------

export interface RagDocumentSummary {
  id: number;
  source_uri: string;
  title: string | null;
  mime_type: string;
  size_bytes: number;
  version: number;
  status: string;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface RagDocumentDetail extends RagDocumentSummary {
  content_hash: string;
  meta: Record<string, unknown>;
  owner_id: string | null;
  error: string | null;
}

export interface RagDocumentList {
  items: RagDocumentSummary[];
  total: number;
  page: number;
  size: number;
}

export interface RagDocumentUploadResponse {
  document_id: number;
  job_id: number;
  status: string;
  message: string;
}

export interface RagChunkSummary {
  id: number;
  document_id: number;
  chunk_index: number;
  content: string;
  token_count: number | null;
  meta: Record<string, unknown>;
}

export interface RagIngestionJobInfo {
  id: number;
  document_id: number;
  stage: string;
  progress: number;
  total_chunks: number | null;
  processed_chunks: number;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
}

// Day 23：策略
export interface ChunkingStrategyInfo {
  name: string;
  label: string;
  description: string;
  default_options: Record<string, unknown>;
}

export interface ChunkPreviewItem {
  chunk_index: number;
  content: string;
  content_hash: string;
  token_count: number | null;
  metadata: Record<string, unknown>;
}

export interface StrategyPreviewResult {
  strategy: string;
  chunks: ChunkPreviewItem[];
  chunk_count: number;
  total_chars: number;
  avg_chars: number;
  min_chars: number;
  max_chars: number;
  avg_tokens: number | null;
  error: string | null;
}

export interface ChunkingPreviewResponse {
  source: string;
  document_id: number | null;
  text_length: number;
  results: StrategyPreviewResult[];
}

// Day 24：搜索
export interface SearchResultItem {
  chunk_id: number;
  document_id: number;
  content: string;
  score: number;
  retriever: string;
  rank: number;
  meta: Record<string, unknown>;
}

export interface SearchResponse {
  query: string;
  mode: string;
  total: number;
  results: SearchResultItem[];
  elapsed_ms: number;
}

// Day 25：Query 变换
export interface QueryTransformResponse {
  original_query: string;
  transform: string;
  queries: string[];
  filter_hints: Record<string, unknown>;
  reasoning: string;
  elapsed_ms: number;
}

// Day 26：Reranker
export interface RankedResultItem {
  chunk_id: number;
  document_id: number;
  content: string;
  score: number;
  rerank_score: number;
  rank: number;
  retriever: string;
  meta: Record<string, unknown>;
}

export interface RerankResponse {
  query: string;
  reranker: string;
  total: number;
  results: RankedResultItem[];
  elapsed_ms: number;
}

// Day 30：Generation
export interface CitedChunkItem {
  ref_number: number;
  chunk_id: number;
  snippet: string;
  source_url: string;
  document_id: number;
}

export interface FaithfulnessInfo {
  score: number;
  supported_count: number;
  unsupported_count: number;
  is_faithful: boolean;
  unsupported_sentences: string[];
}

export interface RagGenerateResponse {
  query: string;
  answer: string;
  citations: CitedChunkItem[];
  faithfulness: FaithfulnessInfo | null;
  compressed_token_count: number;
  original_chunk_count: number;
  compressed_chunk_count: number;
  model: string;
  elapsed_ms: number;
}
