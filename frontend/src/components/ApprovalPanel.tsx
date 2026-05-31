import { useState } from "react";
import type { ApproveRequest, InterruptPayload } from "../types";
import { api, ApiError } from "../api";

// 审批面板
// 依赖 /run 或 /approve 返回的 InterruptPayload 渲染
// 按钮：[通过] [打回修改（需填反馈）]
// 通过或打回后调用 onApproved 让父组件刷新详情 & 决定下一步 UI

interface Props {
  interrupt: InterruptPayload;
  onApproved: (next: "approved" | "revise") => void;
  onSubmitApproval?: (req: ApproveRequest) => Promise<"approved" | "revise">;
}

export default function ApprovalPanel({
  interrupt,
  onApproved,
  onSubmitApproval,
}: Props) {
  const [feedback, setFeedback] = useState("");
  const [saveToMemory, setSaveToMemory] = useState(true);
  const [mode, setMode] = useState<"idle" | "approve" | "revise">("idle");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (approved: boolean) => {
    if (submitting) return;
    if (!approved && !feedback.trim()) {
      setError("打回修改需要填写反馈");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const req: ApproveRequest = {
        approved,
        feedback: feedback.trim() || undefined,
        save_to_memory: !approved && saveToMemory,
      };
      let next: "approved" | "revise";
      if (onSubmitApproval) {
        next = await onSubmitApproval(req);
      } else {
        await api.approveTask(interrupt.task_id, req);
        next = approved ? "approved" : "revise";
      }
      onApproved(next);
      setFeedback("");
      setMode("idle");
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else {
        setError("提交失败");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="bg-white rounded-lg border border-accent-500/30 shadow-sm">
      <div className="px-5 py-3 bg-accent-500/5 border-b border-accent-500/20 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-accent-500 animate-pulse-dot"></span>
          <span className="font-semibold text-brand-900">人工审批</span>
          <span className="text-xs text-brand-500">
            · 已修改 {interrupt.revision_count} 轮
          </span>
        </div>
        <div className="text-xs text-brand-500">
          LangGraph <code className="text-accent-600">interrupt()</code> 暂停中
        </div>
      </div>

      <div className="px-5 py-4">
        {/* 评分摘要 */}
        <div className="flex items-center gap-4 mb-4 text-sm">
          <div>
            <span className="text-brand-500">Reviewer 自动评分：</span>
            <span
              className={`font-bold text-lg ${
                interrupt.review_score >= 7
                  ? "text-emerald-600"
                  : "text-accent-600"
              }`}
            >
              {interrupt.review_score}/10
            </span>
          </div>
          {interrupt.review_feedback && (
            <details className="text-xs text-brand-500">
              <summary className="cursor-pointer hover:text-brand-700">
                展开自动反馈 JSON
              </summary>
              <pre className="mt-2 p-2 bg-brand-50 rounded text-[11px] overflow-x-auto max-w-xl">
                {interrupt.review_feedback}
              </pre>
            </details>
          )}
        </div>

        {/* 草稿全文 */}
        <div className="mb-4">
          <div className="text-xs font-medium text-brand-700 mb-1">
            待审批草稿
          </div>
          <div className="max-h-80 overflow-y-auto border border-brand-100 rounded-md p-3 text-sm text-brand-900 bg-brand-50/40 whitespace-pre-wrap">
            {interrupt.draft || "(空)"}
          </div>
        </div>

        {/* 决策区 */}
        {mode === "idle" && (
          <div className="flex gap-3">
            <button
              onClick={() => setMode("approve")}
              className="flex-1 px-4 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white font-medium rounded-md transition-colors"
            >
              ✓ 通过审批
            </button>
            <button
              onClick={() => setMode("revise")}
              className="flex-1 px-4 py-2.5 bg-white hover:bg-accent-500/5 text-accent-600 border border-accent-500 font-medium rounded-md transition-colors"
            >
              ✗ 打回修改
            </button>
          </div>
        )}

        {mode === "approve" && (
          <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-md">
            <p className="text-sm text-brand-700 mb-2">
              确认通过？通过后工作流将走到 END，final_content 写入 DB。
            </p>
            <div className="flex gap-2">
              <button
                onClick={() => submit(true)}
                disabled={submitting}
                className="px-4 py-2 bg-emerald-600 hover:bg-emerald-700 disabled:bg-emerald-400 text-white rounded-md text-sm"
              >
                {submitting ? "提交中..." : "确认通过"}
              </button>
              <button
                onClick={() => setMode("idle")}
                disabled={submitting}
                className="px-4 py-2 bg-white hover:bg-brand-50 text-brand-700 border border-brand-100 rounded-md text-sm"
              >
                取消
              </button>
            </div>
          </div>
        )}

        {mode === "revise" && (
          <div className="p-3 bg-accent-500/5 border border-accent-500/30 rounded-md">
            <label className="block text-sm text-brand-700 mb-1">
              修改反馈（Writer 会按此重写，最高优先级）*
            </label>
            <textarea
              value={feedback}
              onChange={(e) => setFeedback(e.target.value)}
              placeholder="例如：开头太水，请用 3 条数据点引入；不要用「小伙伴们」"
              rows={3}
              className="w-full px-3 py-2 border border-brand-100 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-accent-500/50 focus:border-accent-500 resize-none mb-2"
            />
            <label className="flex items-start gap-2 text-xs text-brand-600 mb-3">
              <input
                type="checkbox"
                checked={saveToMemory}
                onChange={(e) => setSaveToMemory(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-brand-100 text-accent-500 focus:ring-accent-500/50"
              />
              <span>保存为该平台长期记忆，后续同平台任务会参考这条反馈</span>
            </label>
            <div className="flex gap-2">
              <button
                onClick={() => submit(false)}
                disabled={submitting || !feedback.trim()}
                className="px-4 py-2 bg-accent-500 hover:bg-accent-600 disabled:bg-brand-500/50 disabled:cursor-not-allowed text-white rounded-md text-sm"
              >
                {submitting ? "提交中..." : "确认打回"}
              </button>
              <button
                onClick={() => setMode("idle")}
                disabled={submitting}
                className="px-4 py-2 bg-white hover:bg-brand-50 text-brand-700 border border-brand-100 rounded-md text-sm"
              >
                取消
              </button>
            </div>
          </div>
        )}

        {error && (
          <div className="mt-3 px-3 py-2 bg-rose-50 border border-rose-200 text-rose-700 text-sm rounded-md">
            {error}
          </div>
        )}
      </div>
    </div>
  );
}
