import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import type { TaskResponse } from "../types";
import { api, ApiError } from "../api";
import StatusBadge, { PlatformBadge } from "../components/StatusBadge";
import CreateTaskForm from "../components/CreateTaskForm";

// 任务列表页（首页）
// 左：创建表单；右：任务列表（按时间倒序）
// 创建成功自动刷新 + 跳转到详情页

export default function TaskListPage() {
  const [tasks, setTasks] = useState<TaskResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.listTasks();
      setTasks(list);
    } catch (err) {
      if (err instanceof ApiError) setError(err.detail);
      else setError("无法加载任务列表，请确认后端已启动（uvicorn :8000）");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleCreated = (taskId: number) => {
    navigate(`/tasks/${taskId}`);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
      {/* 左：创建表单 */}
      <div className="lg:col-span-2">
        <CreateTaskForm onCreated={handleCreated} />

        {/* 小贴士 */}
        <div className="mt-4 p-4 bg-brand-900 text-brand-100 text-xs rounded-md">
          <div className="font-semibold mb-2 text-white">工作流概览</div>
          <pre className="leading-relaxed">
            {`Research Agent  (MCP: web+rag)
    ↓
Writer Agent    (平台风格差异化)
    ↓
Reviewer Agent  (score < 7 打回, 最多 3 次)
    ↓
approve_gate    (interrupt 暂停, HITL)
    ↓
approved / revise_by_human`}
          </pre>
        </div>
      </div>

      {/* 右：任务列表 */}
      <div className="lg:col-span-3">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-base font-semibold text-brand-900">任务列表</h2>
          <button
            onClick={refresh}
            className="text-xs text-accent-600 hover:text-accent-500"
          >
            刷新
          </button>
        </div>

        {error && (
          <div className="mb-3 px-3 py-2 bg-rose-50 border border-rose-200 text-rose-700 text-sm rounded-md">
            {error}
          </div>
        )}

        {loading ? (
          <div className="py-12 text-center text-brand-500 text-sm">
            加载中...
          </div>
        ) : tasks.length === 0 ? (
          <div className="py-12 text-center text-brand-500 text-sm bg-white rounded-lg border border-dashed border-brand-100">
            暂无任务，从左侧创建第一个吧
          </div>
        ) : (
          <ul className="space-y-2">
            {tasks.map((t) => (
              <li
                key={t.id}
                onClick={() => navigate(`/tasks/${t.id}`)}
                className="bg-white border border-brand-100 rounded-lg p-4 cursor-pointer hover:border-accent-500/50 hover:shadow-sm transition-all"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs text-brand-500 font-mono">
                        #{t.id}
                      </span>
                      <PlatformBadge platform={t.platform} />
                      <StatusBadge status={t.status} />
                    </div>
                    <h3 className="font-medium text-brand-900 truncate">
                      {t.topic}
                    </h3>
                    {t.requirements && (
                      <p className="text-xs text-brand-500 mt-1 line-clamp-1">
                        {t.requirements}
                      </p>
                    )}
                  </div>
                  <div className="text-xs text-brand-500 whitespace-nowrap">
                    {formatDate(t.created_at)}
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function formatDate(iso: string): string {
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}/${d.getDate()} ${pad(d.getHours())}:${pad(
    d.getMinutes()
  )}`;
}
