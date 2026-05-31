import { useState } from "react";
import type { Platform } from "../types";
import { api, ApiError } from "../api";

// 创建任务表单
// 4 个平台按钮组 + 主题输入 + 额外要求（textarea）
// 提交成功后通过 onCreated 回调通知外层刷新列表

interface Props {
  onCreated: (taskId: number) => void;
}

const PLATFORM_OPTIONS: { value: Platform; label: string; hint: string }[] = [
  { value: "wechat", label: "公众号", hint: "1500-3000字 · 深度" },
  { value: "xiaohongshu", label: "小红书", hint: "500-1000字 · emoji" },
  { value: "zhihu", label: "知乎", hint: "2000-5000字 · 专业" },
  { value: "weibo", label: "微博", hint: "100-300字 · 短平快" },
];

export default function CreateTaskForm({ onCreated }: Props) {
  const [topic, setTopic] = useState("");
  const [platform, setPlatform] = useState<Platform>("xiaohongshu");
  const [requirements, setRequirements] = useState("");
  const [useWebSearch, setUseWebSearch] = useState(true);
  const [useKnowledgeSearch, setUseKnowledgeSearch] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!topic.trim() || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const task = await api.createTask({
        topic: topic.trim(),
        platform,
        requirements: requirements.trim() || undefined,
        use_web_search: useWebSearch,
        use_knowledge_search: useKnowledgeSearch,
      });
      setTopic("");
      setRequirements("");
      onCreated(task.id);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else {
        setError("创建失败，请稍后重试");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="bg-white rounded-lg border border-brand-100 p-5 shadow-sm"
    >
      <h2 className="text-base font-semibold text-brand-900 mb-4">
        新建内容创作任务
      </h2>

      {/* 主题 */}
      <label className="block mb-4">
        <span className="block text-xs font-medium text-brand-700 mb-1">
          主题 *
        </span>
        <input
          type="text"
          value={topic}
          onChange={(e) => setTopic(e.target.value)}
          placeholder="例如：AI Agent 面试指南"
          className="w-full px-3 py-2 border border-brand-100 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-accent-500/50 focus:border-accent-500"
          maxLength={200}
          required
        />
      </label>

      {/* 平台 */}
      <div className="mb-4">
        <span className="block text-xs font-medium text-brand-700 mb-1">
          目标平台 *
        </span>
        <div className="grid grid-cols-4 gap-2">
          {PLATFORM_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => setPlatform(opt.value)}
              className={`px-3 py-2 rounded-md border text-sm transition-all ${
                platform === opt.value
                  ? "bg-accent-500 text-white border-accent-500 shadow-sm"
                  : "bg-white text-brand-700 border-brand-100 hover:border-accent-500/50"
              }`}
            >
              <div className="font-medium">{opt.label}</div>
              <div
                className={`text-[11px] mt-0.5 ${
                  platform === opt.value ? "text-white/80" : "text-brand-500"
                }`}
              >
                {opt.hint}
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* 额外要求 */}
      <label className="block mb-4">
        <span className="block text-xs font-medium text-brand-700 mb-1">
          额外要求（可选）
        </span>
        <textarea
          value={requirements}
          onChange={(e) => setRequirements(e.target.value)}
          placeholder="例如：面向 Java 转 AI 的同学 / 关键词：LangGraph、HITL、MCP / 带 3 个代码示例"
          rows={3}
          className="w-full px-3 py-2 border border-brand-100 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-accent-500/50 focus:border-accent-500 resize-none"
        />
      </label>

      <div className="mb-4">
        <span className="block text-xs font-medium text-brand-700 mb-1">
          调研数据源
        </span>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <label className="flex items-start gap-2 rounded-md border border-brand-100 bg-white px-3 py-2 text-sm text-brand-700 hover:border-accent-500/50">
            <input
              type="checkbox"
              checked={useWebSearch}
              onChange={(e) => setUseWebSearch(e.target.checked)}
              className="mt-1 accent-accent-500"
            />
            <span>
              <span className="block font-medium text-brand-900">联网搜索</span>
              <span className="block text-[11px] text-brand-500">
                Tavily / DuckDuckGo 实时资料
              </span>
            </span>
          </label>
          <label className="flex items-start gap-2 rounded-md border border-brand-100 bg-white px-3 py-2 text-sm text-brand-700 hover:border-accent-500/50">
            <input
              type="checkbox"
              checked={useKnowledgeSearch}
              onChange={(e) => setUseKnowledgeSearch(e.target.checked)}
              className="mt-1 accent-accent-500"
            />
            <span>
              <span className="block font-medium text-brand-900">知识库检索</span>
              <span className="block text-[11px] text-brand-500">
                本地学习笔记 RAG
              </span>
            </span>
          </label>
        </div>
      </div>

      {error && (
        <div className="mb-3 px-3 py-2 bg-rose-50 border border-rose-200 text-rose-700 text-sm rounded-md">
          {error}
        </div>
      )}

      <button
        type="submit"
        disabled={submitting || !topic.trim()}
        className="w-full px-4 py-2.5 bg-accent-500 hover:bg-accent-600 disabled:bg-brand-500/50 disabled:cursor-not-allowed text-white font-medium rounded-md transition-colors shadow-sm"
      >
        {submitting ? "创建中..." : "创建任务"}
      </button>
    </form>
  );
}
