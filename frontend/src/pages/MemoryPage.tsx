import { useCallback, useEffect, useMemo, useState } from "react";

import { api, ApiError } from "../api";
import type {
  AgentMemory,
  AgentMemoryKind,
  Platform,
} from "../types";

const PLATFORMS: { value: Platform; label: string }[] = [
  { value: "wechat", label: "公众号" },
  { value: "xiaohongshu", label: "小红书" },
  { value: "zhihu", label: "知乎" },
  { value: "weibo", label: "微博" },
];

const KIND_OPTIONS: { value: AgentMemoryKind; label: string }[] = [
  { value: "feedback_rule", label: "反馈规则" },
  { value: "style_tone", label: "风格基调" },
  { value: "avoid", label: "避免事项" },
];

export default function MemoryPage() {
  const [platform, setPlatform] = useState<Platform>("wechat");
  const [memories, setMemories] = useState<AgentMemory[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [kind, setKind] = useState<AgentMemoryKind>("feedback_rule");
  const [content, setContent] = useState("");

  const currentEditing = useMemo(
    () => memories.find((item) => item.id === editingId) ?? null,
    [editingId, memories]
  );

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setMemories(await api.listMemories({ platform }));
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "无法加载长期记忆");
    } finally {
      setLoading(false);
    }
  }, [platform]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const resetForm = () => {
    setEditingId(null);
    setKind("feedback_rule");
    setContent("");
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!content.trim() || saving) return;
    setSaving(true);
    setError(null);
    try {
      if (currentEditing) {
        await api.updateMemory(currentEditing.id, {
          platform,
          kind,
          content: content.trim(),
        });
      } else {
        await api.createMemory({
          platform,
          kind,
          content: content.trim(),
        });
      }
      resetForm();
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "保存失败");
    } finally {
      setSaving(false);
    }
  };

  const beginEdit = (memory: AgentMemory) => {
    setEditingId(memory.id);
    setKind(memory.kind);
    setContent(memory.content);
  };

  const toggleEnabled = async (memory: AgentMemory) => {
    setError(null);
    try {
      await api.updateMemory(memory.id, { enabled: !memory.enabled });
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "状态更新失败");
    }
  };

  const remove = async (memory: AgentMemory) => {
    setError(null);
    try {
      await api.deleteMemory(memory.id);
      if (editingId === memory.id) resetForm();
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "删除失败");
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
      <section className="lg:col-span-2 bg-white border border-brand-100 rounded-lg p-5 h-fit">
        <h1 className="text-base font-semibold text-brand-900 mb-4">
          记忆管理
        </h1>

        <div className="mb-4">
          <span className="block text-xs font-medium text-brand-700 mb-1">
            平台
          </span>
          <div className="grid grid-cols-2 gap-2">
            {PLATFORMS.map((item) => (
              <button
                key={item.value}
                type="button"
                onClick={() => {
                  setPlatform(item.value);
                  resetForm();
                }}
                className={`px-3 py-2 rounded-md border text-sm transition-colors ${
                  platform === item.value
                    ? "bg-accent-500 text-white border-accent-500"
                    : "bg-white text-brand-700 border-brand-100 hover:border-accent-500/50"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={submit}>
          <label className="block mb-4">
            <span className="block text-xs font-medium text-brand-700 mb-1">
              类型
            </span>
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as AgentMemoryKind)}
              className="w-full px-3 py-2 border border-brand-100 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-accent-500/50"
            >
              {KIND_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>

          <label className="block mb-4">
            <span className="block text-xs font-medium text-brand-700 mb-1">
              内容
            </span>
            <textarea
              value={content}
              onChange={(e) => setContent(e.target.value)}
              rows={5}
              placeholder="例如：开头用具体数据或冲突观点，不要泛泛铺垫"
              className="w-full px-3 py-2 border border-brand-100 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-accent-500/50 resize-none"
            />
          </label>

          {error && (
            <div className="mb-3 px-3 py-2 bg-rose-50 border border-rose-200 text-rose-700 text-sm rounded-md">
              {error}
            </div>
          )}

          <div className="flex gap-2">
            <button
              type="submit"
              disabled={saving || !content.trim()}
              className="flex-1 px-4 py-2.5 bg-accent-500 hover:bg-accent-600 disabled:bg-brand-500/50 text-white font-medium rounded-md"
            >
              {saving ? "保存中..." : currentEditing ? "保存修改" : "新增记忆"}
            </button>
            {currentEditing && (
              <button
                type="button"
                onClick={resetForm}
                className="px-4 py-2.5 bg-white hover:bg-brand-50 text-brand-700 border border-brand-100 rounded-md"
              >
                取消
              </button>
            )}
          </div>
        </form>
      </section>

      <section className="lg:col-span-3">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-base font-semibold text-brand-900">
            {PLATFORMS.find((item) => item.value === platform)?.label}长期记忆
          </h2>
          <button
            onClick={refresh}
            className="text-xs text-accent-600 hover:text-accent-500"
          >
            刷新
          </button>
        </div>

        {loading ? (
          <div className="py-12 text-center text-brand-500 text-sm bg-white rounded-lg border border-brand-100">
            加载中...
          </div>
        ) : memories.length === 0 ? (
          <div className="py-12 text-center text-brand-500 text-sm bg-white rounded-lg border border-dashed border-brand-100">
            暂无长期记忆
          </div>
        ) : (
          <ul className="space-y-3">
            {memories.map((memory) => (
              <li
                key={memory.id}
                className={`bg-white border rounded-lg p-4 ${
                  memory.enabled ? "border-brand-100" : "border-brand-100 opacity-60"
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 mb-2">
                      <span className="text-xs px-2 py-0.5 rounded bg-brand-50 text-brand-700">
                        {getKindLabel(memory.kind)}
                      </span>
                      <span className="text-xs px-2 py-0.5 rounded bg-sky-50 text-sky-700">
                        {getSourceLabel(memory.source)}
                      </span>
                      {memory.task_id && (
                        <span className="text-xs font-mono text-brand-500">
                          task-{memory.task_id}
                        </span>
                      )}
                    </div>
                    <p className="text-sm text-brand-900 whitespace-pre-wrap leading-relaxed">
                      {memory.content}
                    </p>
                    <p className="text-xs text-brand-500 mt-2">
                      更新于 {formatDate(memory.updated_at)}
                    </p>
                  </div>
                  <div className="flex flex-col gap-2">
                    <button
                      onClick={() => toggleEnabled(memory)}
                      className="px-3 py-1.5 text-xs rounded-md border border-brand-100 text-brand-700 hover:bg-brand-50"
                    >
                      {memory.enabled ? "禁用" : "启用"}
                    </button>
                    <button
                      onClick={() => beginEdit(memory)}
                      className="px-3 py-1.5 text-xs rounded-md border border-brand-100 text-brand-700 hover:bg-brand-50"
                    >
                      编辑
                    </button>
                    <button
                      onClick={() => remove(memory)}
                      className="px-3 py-1.5 text-xs rounded-md border border-rose-200 text-rose-600 hover:bg-rose-50"
                    >
                      删除
                    </button>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

function getKindLabel(kind: AgentMemoryKind): string {
  if (kind === "style_tone") return "风格基调";
  if (kind === "avoid") return "避免事项";
  return "反馈规则";
}

function getSourceLabel(source: AgentMemory["source"]): string {
  if (source === "seed") return "默认种子";
  if (source === "human_feedback") return "人工反馈";
  return "手动添加";
}

function formatDate(iso: string): string {
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}/${d.getDate()} ${pad(d.getHours())}:${pad(
    d.getMinutes()
  )}`;
}
