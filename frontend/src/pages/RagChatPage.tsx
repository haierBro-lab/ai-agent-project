import { useCallback, useEffect, useRef, useState } from "react";
import type { CitedChunkItem, FaithfulnessInfo, RagGenerateResponse } from "../types";
import { api, ApiError } from "../api";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  response?: RagGenerateResponse;
}

export default function RagChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = useCallback(async () => {
    const query = input.trim();
    if (!query || sending) return;

    setInput("");
    setError(null);
    setSending(true);

    setMessages((prev) => [...prev, { role: "user", content: query }]);

    try {
      const res = await api.ragGenerate({ query, top_k: 6, check_faithfulness: false });
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.answer, response: res },
      ]);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "请求失败，请重试");
      // 回滚用户消息
      setMessages((prev) => prev.slice(0, -1));
      setInput(query);
    } finally {
      setSending(false);
      // 恢复焦点
      textareaRef.current?.focus();
    }
  }, [input, sending]);

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  return (
    <div className="flex flex-col lg:flex-row gap-5 h-full min-h-[600px]">
      {/* 左侧：Chat UI */}
      <div className="flex flex-col flex-1 lg:w-2/3 bg-white border border-brand-100 rounded-lg overflow-hidden">
        {/* 标题栏 */}
        <div className="px-5 py-3 border-b border-brand-100 flex items-center justify-between">
          <div>
            <h1 className="text-base font-semibold text-brand-900">RAG Chat</h1>
            <p className="text-xs text-brand-500 mt-0.5">
              Day 35 · 向量检索 + 引用标注 · top_k=6
            </p>
          </div>
          <button
            onClick={() => { setMessages([]); setError(null); }}
            className="px-3 py-1.5 text-xs text-brand-700 bg-white border border-brand-100 hover:border-accent-500 rounded-md"
          >
            清空对话
          </button>
        </div>

        {/* 消息历史 */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-center text-brand-500 text-sm py-16">
              <span className="text-3xl mb-3">◆</span>
              <p>输入问题，开始检索知识库</p>
              <p className="text-xs mt-1 text-brand-500/70">
                回复中的 [N] 标注对应引用来源
              </p>
            </div>
          )}
          {messages.map((msg, i) => (
            <MessageBubble key={i} message={msg} />
          ))}
          {sending && (
            <div className="flex justify-start">
              <div className="bg-brand-50 border border-brand-100 rounded-lg px-4 py-3 text-sm text-brand-500 animate-pulse">
                生成中...
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* 错误提示 */}
        {error && (
          <div className="mx-5 mb-2 px-4 py-2 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* 输入区 */}
        <div className="border-t border-brand-100 px-4 py-3 flex gap-3 items-end bg-brand-50">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="输入问题（Enter 发送，Shift+Enter 换行）"
            rows={2}
            disabled={sending}
            className="flex-1 resize-none rounded-md border border-brand-100 bg-white px-3 py-2 text-sm text-brand-900 placeholder:text-brand-500/60 focus:outline-none focus:border-accent-500 disabled:opacity-50"
          />
          <button
            onClick={send}
            disabled={sending || !input.trim()}
            className="px-4 py-2 bg-accent-500 hover:bg-accent-600 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-medium rounded-md transition-colors"
          >
            {sending ? "生成中..." : "发送"}
          </button>
        </div>
      </div>

      {/* 右侧：GraphRAG 面板 */}
      <div className="lg:w-1/3">
        <GraphPanel />
      </div>
    </div>
  );
}

// ------------------------------------------------------------
// MessageBubble
// ------------------------------------------------------------

function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] px-4 py-2.5 rounded-lg bg-accent-500 text-white text-sm leading-relaxed">
          {message.content}
        </div>
      </div>
    );
  }

  const { response } = message;
  const citations = response?.citations ?? [];

  return (
    <div className="flex justify-start">
      <div className="max-w-[90%] bg-white border border-brand-100 rounded-lg px-4 py-3 space-y-3">
        {/* 正文：处理 [N] 引用标注 */}
        <div className="text-sm text-brand-900 leading-relaxed">
          <CitedText text={message.content} citations={citations} />
        </div>

        {/* 引用来源列表 */}
        {citations.length > 0 && (
          <div className="border-t border-brand-100 pt-2 space-y-1">
            <p className="text-[11px] text-brand-500 font-medium">引用来源</p>
            {citations.map((c) => (
              <div key={c.ref_number} className="flex gap-1.5 text-[11px] text-brand-700">
                <span className="text-accent-500 font-medium shrink-0">[{c.ref_number}]</span>
                <span className="line-clamp-1">{c.snippet.slice(0, 50)}{c.snippet.length > 50 ? "…" : ""}</span>
              </div>
            ))}
          </div>
        )}

        {/* Faithfulness */}
        {response?.faithfulness && (
          <FaithfulnessBadge info={response.faithfulness} />
        )}

        {/* 元信息 */}
        {response && (
          <div className="text-[10px] text-brand-500 flex gap-3">
            <span>{response.model}</span>
            <span>{response.elapsed_ms}ms</span>
            <span>{response.compressed_chunk_count}/{response.original_chunk_count} chunks</span>
          </div>
        )}
      </div>
    </div>
  );
}

// split 方式处理 [N] 避免 XSS
function CitedText({
  text,
  citations,
}: {
  text: string;
  citations: CitedChunkItem[];
}) {
  const citationMap = new Map(citations.map((c) => [c.ref_number, c]));
  // 按 [数字] 切割，奇数索引是捕获的数字
  const parts = text.split(/\[(\d+)\]/);

  return (
    <>
      {parts.map((part, i) => {
        if (i % 2 === 0) return <span key={i}>{part}</span>;
        const refNum = parseInt(part, 10);
        const citation = citationMap.get(refNum);
        const tooltip = citation
          ? `[${refNum}] ${citation.snippet.slice(0, 120)}${citation.snippet.length > 120 ? "…" : ""}`
          : `[${refNum}]`;
        return (
          <span
            key={i}
            title={tooltip}
            className="text-accent-500 underline underline-offset-2 cursor-help font-medium"
          >
            [{refNum}]
          </span>
        );
      })}
    </>
  );
}

function FaithfulnessBadge({ info }: { info: FaithfulnessInfo }) {
  const scorePct = Math.round(info.score * 100);
  const tone = info.is_faithful ? "text-emerald-600 bg-emerald-50 border-emerald-200" : "text-rose-600 bg-rose-50 border-rose-200";
  return (
    <div className={`inline-flex items-center gap-2 px-2.5 py-1 rounded border text-[11px] font-medium ${tone}`}>
      <span>{info.is_faithful ? "忠实" : "不忠实"}</span>
      <span className="opacity-60">|</span>
      <span>score {scorePct}%</span>
      <span className="opacity-60">|</span>
      <span>不支持句 {info.unsupported_count}</span>
    </div>
  );
}

// ------------------------------------------------------------
// GraphPanel
// ------------------------------------------------------------

const MOCK_NODES = [
  { id: "rag", label: "RAG", cx: 80, cy: 60 },
  { id: "emb", label: "Embedding", cx: 220, cy: 40 },
  { id: "lc", label: "LangChain", cx: 220, cy: 130 },
  { id: "neo", label: "Neo4j", cx: 80, cy: 150 },
  { id: "vec", label: "VectorDB", cx: 150, cy: 100 },
];

const MOCK_EDGES = [
  { from: "rag", to: "vec" },
  { from: "vec", to: "emb" },
  { from: "lc", to: "rag" },
  { from: "neo", to: "rag" },
  { from: "lc", to: "vec" },
];

function GraphPanel() {
  const nodeMap = new Map(MOCK_NODES.map((n) => [n.id, n]));

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-5 space-y-4 h-full">
      <div>
        <h2 className="text-base font-semibold text-brand-900">GraphRAG 知识图谱</h2>
        <p className="text-xs text-brand-500 mt-1 leading-relaxed">
          GraphRAG 通过 Neo4j 存储实体关系，支持子图检索和社区摘要。
        </p>
      </div>

      {/* SVG 有向图演示 */}
      <div className="bg-brand-50 rounded-lg p-3 border border-brand-100">
        <svg
          viewBox="0 0 300 200"
          className="w-full"
          aria-label="GraphRAG 示意图"
        >
          <defs>
            <marker
              id="arrowhead"
              markerWidth="8"
              markerHeight="6"
              refX="8"
              refY="3"
              orient="auto"
            >
              <polygon points="0 0, 8 3, 0 6" fill="#64748b" />
            </marker>
          </defs>

          {/* 边 */}
          {MOCK_EDGES.map((edge, i) => {
            const src = nodeMap.get(edge.from)!;
            const dst = nodeMap.get(edge.to)!;
            // 缩短箭头线段，不穿过节点圆
            const dx = dst.cx - src.cx;
            const dy = dst.cy - src.cy;
            const len = Math.sqrt(dx * dx + dy * dy);
            const r = 18;
            const x1 = src.cx + (dx / len) * r;
            const y1 = src.cy + (dy / len) * r;
            const x2 = dst.cx - (dx / len) * (r + 2);
            const y2 = dst.cy - (dy / len) * (r + 2);
            return (
              <line
                key={i}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke="#94a3b8"
                strokeWidth="1.5"
                markerEnd="url(#arrowhead)"
              />
            );
          })}

          {/* 节点 */}
          {MOCK_NODES.map((node) => (
            <g key={node.id}>
              <circle
                cx={node.cx}
                cy={node.cy}
                r={18}
                fill="white"
                stroke="#6366f1"
                strokeWidth="1.5"
              />
              <text
                x={node.cx}
                y={node.cy + 4}
                textAnchor="middle"
                fontSize="9"
                fill="#312e81"
                fontWeight="600"
              >
                {node.label}
              </text>
            </g>
          ))}
        </svg>
        <p className="text-[10px] text-brand-500 text-center mt-1">
          静态演示 · 启动 Neo4j 后实体图将实时更新
        </p>
      </div>

      {/* 能力说明 */}
      <div className="space-y-2">
        {[
          { label: "子图检索", desc: "沿实体关系边展开上下文" },
          { label: "社区摘要", desc: "对高度连通子图生成摘要" },
          { label: "实体消歧", desc: "合并同义节点，减少碎片" },
        ].map((item) => (
          <div key={item.label} className="flex gap-2 text-xs">
            <span className="shrink-0 px-1.5 py-0.5 bg-brand-100 text-brand-700 rounded text-[11px] font-medium">
              {item.label}
            </span>
            <span className="text-brand-500">{item.desc}</span>
          </div>
        ))}
      </div>

      <div className="px-3 py-2 bg-amber-50 border border-amber-200 rounded-md text-[11px] text-amber-800">
        当前为演示模式。启动 Neo4j 并配置 <code>NEO4J_URI</code> 后开启图检索。
      </div>
    </div>
  );
}
