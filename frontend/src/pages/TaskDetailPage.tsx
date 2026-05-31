import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { api, ApiError, createTaskStream, streamApproval } from "../api";
import ApprovalPanel from "../components/ApprovalPanel";
import StatusBadge, { PlatformBadge } from "../components/StatusBadge";
import {
  getPersistedContentSections,
  restoreInterruptPayload,
} from "../taskDetailState";
import type {
  InterruptPayload,
  ApproveRequest,
  SseDoneEvent,
  SseErrorEvent,
  SseInterruptEvent,
  SseReviewEvent,
  SseStatusEvent,
  SseTokenEvent,
  TaskDetail,
} from "../types";

interface SseLogLine {
  id: number;
  type: "status" | "token" | "review" | "interrupt" | "done" | "error";
  agent?: string;
  text: string;
  score?: number;
  passed?: boolean;
}

export default function TaskDetailPage() {
  const { id } = useParams<{ id: string }>();
  const taskId = Number(id);

  const [task, setTask] = useState<TaskDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [sseLog, setSseLog] = useState<SseLogLine[]>([]);
  const [streamingDraft, setStreamingDraft] = useState("");
  const [currentAgent, setCurrentAgent] = useState("");
  const [interruptPayload, setInterruptPayload] =
    useState<InterruptPayload | null>(null);

  const esRef = useRef<EventSource | null>(null);
  const logIdRef = useRef(0);

  const appendLog = useCallback((line: Omit<SseLogLine, "id">) => {
    setSseLog((prev) => [...prev, { ...line, id: ++logIdRef.current }]);
  }, []);

  const fetchTask = useCallback(async () => {
    try {
      const nextTask = await api.getTask(taskId);
      setTask(nextTask);
      setError(null);
      return nextTask;
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else {
        setError("加载任务详情失败");
      }
      return null;
    }
  }, [taskId]);

  useEffect(() => {
    setLoading(true);
    fetchTask().finally(() => setLoading(false));

    return () => {
      esRef.current?.close();
      esRef.current = null;
    };
  }, [fetchTask]);

  const handleRun = useCallback(() => {
    if (running) return;

    setRunning(true);
    setSseLog([]);
    setStreamingDraft("");
    setCurrentAgent("");
    setInterruptPayload(null);

    const es = createTaskStream(taskId);
    esRef.current = es;

    es.addEventListener("status", (event) => {
      const data: SseStatusEvent = JSON.parse((event as MessageEvent).data);
      setCurrentAgent(data.agent);
      appendLog({ type: "status", agent: data.agent, text: data.message });
    });

    es.addEventListener("token", (event) => {
      const data: SseTokenEvent = JSON.parse((event as MessageEvent).data);
      if (data.agent === "writer") {
        setStreamingDraft((prev) => prev + data.content);
      }
    });

    es.addEventListener("review", (event) => {
      const data: SseReviewEvent = JSON.parse((event as MessageEvent).data);
      appendLog({
        type: "review",
        agent: "reviewer",
        text: data.message,
        score: data.score,
        passed: data.passed,
      });
    });

    es.addEventListener("interrupt", async (event) => {
      const data: SseInterruptEvent = JSON.parse((event as MessageEvent).data);
      appendLog({
        type: "interrupt",
        agent: "approve_gate",
        text: "工作流已暂停，等待人工审批",
      });

      const latestTask = await fetchTask();
      if (latestTask?.article) {
        setInterruptPayload({
          task_id: taskId,
          topic: latestTask.topic,
          platform: latestTask.platform,
          draft: latestTask.article.draft ?? "",
          review_score: latestTask.article.review_score ?? 0,
          review_feedback: latestTask.article.review_feedback ?? "",
          revision_count: latestTask.article.revision_count ?? 0,
          ...data,
        } as InterruptPayload);
      }
    });

    es.addEventListener("done", (event) => {
      const data: SseDoneEvent = JSON.parse((event as MessageEvent).data);
      appendLog({
        type: "done",
        text: `${data.message} | next_action=${data.next_action}`,
      });
      setRunning(false);
      es.close();
      esRef.current = null;
      fetchTask();
    });

    es.addEventListener("error", (event) => {
      let message = "连接中断";
      const data = (event as MessageEvent).data;

      if (data) {
        try {
          const parsed: SseErrorEvent = JSON.parse(data);
          message = parsed.message;
        } catch {
          // ignore malformed payload
        }
      }

      appendLog({ type: "error", text: message });
      setRunning(false);
      es.close();
      esRef.current = null;
    });
  }, [appendLog, fetchTask, running, taskId]);

  const handleApproved = useCallback(
    async (next: "approved" | "revise") => {
      setInterruptPayload(null);
      const latestTask = await fetchTask();

      if (next === "revise" && latestTask?.status === "awaiting_approval") {
        if (latestTask.article) {
          setInterruptPayload({
            task_id: taskId,
            topic: latestTask.topic,
            platform: latestTask.platform,
            draft: latestTask.article.draft ?? "",
            review_score: latestTask.article.review_score ?? 0,
            review_feedback: latestTask.article.review_feedback ?? "",
            revision_count: latestTask.article.revision_count ?? 0,
          });
        }
      }
    },
    [fetchTask, taskId]
  );

  const handleApprovalStream = useCallback(
    async (req: ApproveRequest): Promise<"approved" | "revise"> => {
      setRunning(true);
      setSseLog([]);
      setStreamingDraft("");
      setCurrentAgent("approve_gate");
      let next: "approved" | "revise" = req.approved ? "approved" : "revise";

      appendLog({
        type: "status",
        agent: "approve_gate",
        text: req.approved ? "提交通过审批" : "提交打回意见",
      });

      try {
        await streamApproval(taskId, req, {
          status: (raw) => {
            const data = raw as SseStatusEvent;
            setCurrentAgent(data.agent);
            appendLog({ type: "status", agent: data.agent, text: data.message });
          },
          token: (raw) => {
            const data = raw as SseTokenEvent;
            if (data.agent === "writer") {
              setStreamingDraft((prev) => prev + data.content);
            }
          },
          review: (raw) => {
            const data = raw as SseReviewEvent;
            appendLog({
              type: "review",
              agent: "reviewer",
              text: data.message,
              score: data.score,
              passed: data.passed,
            });
          },
          interrupt: async (raw) => {
            const data = raw as SseInterruptEvent;
            appendLog({
              type: "interrupt",
              agent: "approve_gate",
              text: "工作流再次暂停，等待人工审批",
            });
            next = "revise";
            const latestTask = await fetchTask();
            if (latestTask?.article) {
              setInterruptPayload({
                task_id: taskId,
                topic: latestTask.topic,
                platform: latestTask.platform,
                draft: latestTask.article.draft ?? "",
                review_score: latestTask.article.review_score ?? 0,
                review_feedback: latestTask.article.review_feedback ?? "",
                revision_count: latestTask.article.revision_count ?? 0,
                ...data,
              } as InterruptPayload);
            }
          },
          done: (raw) => {
            const data = raw as SseDoneEvent;
            next = data.next_action === "approved" ? "approved" : "revise";
            appendLog({
              type: "done",
              text: `${data.message} | next_action=${data.next_action}`,
            });
          },
          error: (raw) => {
            const data = raw as SseErrorEvent;
            appendLog({ type: "error", text: data.message });
          },
        });
        await fetchTask();
        return next;
      } catch (err) {
        const message = err instanceof ApiError ? err.detail : "审批恢复失败";
        appendLog({ type: "error", text: message });
        throw err;
      } finally {
        setRunning(false);
        setCurrentAgent("");
      }
    },
    [appendLog, fetchTask, taskId]
  );

  if (loading) {
    return (
      <div className="py-12 text-center text-brand-500 text-sm">加载中...</div>
    );
  }

  if (error || !task) {
    return (
      <div className="py-12 text-center">
        <div className="text-rose-600 mb-2">{error ?? "任务不存在"}</div>
        <Link to="/tasks" className="text-accent-600 text-sm hover:underline">
          返回列表
        </Link>
      </div>
    );
  }

  const canRun = task.status === "pending";
  const persistedInterruptPayload = restoreInterruptPayload(
    task,
    interruptPayload
  );
  const showApproval =
    persistedInterruptPayload !== null &&
    task.status === "awaiting_approval";
  const contentSections = getPersistedContentSections(task);
  const shouldShowStatusSummary =
    !running && sseLog.length === 0 && contentSections.length === 0;

  return (
    <div className="space-y-6">
      <section className="bg-white border border-brand-100 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4">
          <div className="flex-1">
            <div className="flex items-center gap-2 mb-1">
              <Link
                to="/tasks"
                className="text-xs text-brand-500 hover:text-accent-600"
              >
                ← 返回列表
              </Link>
              <span className="text-xs text-brand-500 font-mono">
                #{task.id}
              </span>
              <PlatformBadge platform={task.platform} />
              <StatusBadge status={task.status} />
            </div>
            <h1 className="text-xl font-semibold text-brand-900 mt-1">
              {task.topic}
            </h1>
            {task.requirements && (
              <p className="text-sm text-brand-500 mt-1">
                要求：{task.requirements}
              </p>
            )}
          </div>
          <div className="flex-shrink-0">
            {canRun ? (
              <button
                onClick={handleRun}
                disabled={running}
                className="px-5 py-2.5 bg-accent-500 hover:bg-accent-600 disabled:bg-brand-500/50 text-white font-medium rounded-md shadow-sm"
              >
                启动工作流
              </button>
            ) : running ? (
              <span className="inline-flex items-center gap-2 text-accent-600 text-sm">
                <span className="w-2 h-2 rounded-full bg-accent-500 animate-pulse-dot"></span>
                运行中
              </span>
            ) : null}
          </div>
        </div>
      </section>

      {(running || sseLog.length > 0) && (
        <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-white border border-brand-100 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-brand-900 mb-3">
              Agent 执行流
              {currentAgent && (
                <span className="ml-2 text-xs font-mono text-accent-600">
                  | {currentAgent}
                </span>
              )}
            </h3>
            <ul className="space-y-1.5 text-xs font-mono max-h-96 overflow-y-auto">
              {sseLog.map((line) => (
                <LogLine key={line.id} line={line} />
              ))}
            </ul>
          </div>

          <div className="bg-white border border-brand-100 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-brand-900 mb-3">
              Writer 实时产出
            </h3>
            <div className="max-h-96 overflow-y-auto bg-brand-50/40 border border-brand-100 rounded-md p-3 text-sm whitespace-pre-wrap">
              {streamingDraft || (
                <span className="text-brand-500 italic">
                  等待 Writer Agent 开始输出...
                </span>
              )}
              {running && currentAgent === "writer" && (
                <span className="inline-block w-2 h-4 align-middle bg-accent-500 ml-0.5 animate-pulse-dot"></span>
              )}
            </div>
          </div>
        </section>
      )}

      {showApproval && persistedInterruptPayload && (
        <section>
          <ApprovalPanel
            interrupt={persistedInterruptPayload}
            onApproved={handleApproved}
            onSubmitApproval={handleApprovalStream}
          />
        </section>
      )}

      {contentSections.map((section) => (
        <section
          key={section.kind}
          className={getSectionClassName(section.kind)}
        >
          <h3 className={getSectionTitleClassName(section.kind)}>
            {getSectionIcon(section.kind)} {section.title}
          </h3>
          <div className="bg-white border border-brand-100 rounded-md p-4 text-sm whitespace-pre-wrap max-h-96 overflow-y-auto">
            {section.content}
          </div>
        </section>
      ))}

      {shouldShowStatusSummary && (
        <section className="bg-white border border-brand-100 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-brand-900 mb-2">
            当前状态
          </h3>
          <p className="text-sm text-brand-600 leading-relaxed">
            {getStatusSummary(task.status)}
          </p>
        </section>
      )}

      {task.agent_runs.length > 0 && (
        <section className="bg-white border border-brand-100 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-brand-900 mb-3">
            Agent 执行日志
            <span className="ml-2 text-xs text-brand-500 font-normal">
              | {task.agent_runs.length} 条记录
            </span>
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-brand-500 border-b border-brand-100">
                  <th className="py-2 pr-3 font-medium">Agent</th>
                  <th className="py-2 pr-3 font-medium">输入摘要</th>
                  <th className="py-2 pr-3 font-medium">输出摘要</th>
                  <th className="py-2 pr-3 font-medium text-right">耗时</th>
                </tr>
              </thead>
              <tbody>
                {task.agent_runs.map((run) => (
                  <tr
                    key={run.id}
                    className="border-b border-brand-100 last:border-0 text-brand-700"
                  >
                    <td className="py-2 pr-3 font-mono">{run.agent_name}</td>
                    <td className="py-2 pr-3 max-w-xs truncate">
                      {run.input_summary ?? "-"}
                    </td>
                    <td className="py-2 pr-3 max-w-xs truncate">
                      {run.output_summary ?? "-"}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono">
                      {run.duration_ms ? `${run.duration_ms}ms` : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

function getSectionClassName(kind: "final" | "draft" | "research"): string {
  if (kind === "final") {
    return "bg-emerald-50 border border-emerald-200 rounded-lg p-5";
  }
  if (kind === "draft") {
    return "bg-amber-50 border border-amber-200 rounded-lg p-5";
  }
  return "bg-sky-50 border border-sky-200 rounded-lg p-5";
}

function getSectionTitleClassName(
  kind: "final" | "draft" | "research"
): string {
  if (kind === "final") return "text-sm font-semibold text-emerald-800 mb-2";
  if (kind === "draft") return "text-sm font-semibold text-amber-800 mb-2";
  return "text-sm font-semibold text-sky-800 mb-2";
}

function getSectionIcon(kind: "final" | "draft" | "research"): string {
  if (kind === "final") return "✓";
  if (kind === "draft") return "✎";
  return "⌕";
}

function getStatusSummary(status: TaskDetail["status"]): string {
  if (status === "pending") {
    return "任务还没有启动，点击右上角按钮后会开始执行工作流。";
  }
  if (status === "researching") {
    return "任务正在调研中。重新进入页面时，会优先展示已经落库的中间内容。";
  }
  if (status === "writing") {
    return "任务正在撰写中。当前还没有新的持久化内容可展示。";
  }
  if (status === "reviewing") {
    return "任务正在审核中。审核完成后，这里会展示草稿或审批状态。";
  }
  if (status === "awaiting_approval") {
    return "任务已经暂停在人工审批节点，下面会显示待审批草稿。";
  }
  if (status === "approved") {
    return "任务已通过审批。";
  }
  if (status === "rejected") {
    return "任务已被拒绝。";
  }
  return "任务执行失败，当前没有可展示的持久化内容。";
}

function LogLine({ line }: { line: SseLogLine }) {
  const prefixColor =
    line.type === "error"
      ? "text-rose-600"
      : line.type === "done"
      ? "text-emerald-600"
      : line.type === "review"
      ? line.passed
        ? "text-emerald-600"
        : "text-accent-600"
      : line.type === "interrupt"
      ? "text-accent-600"
      : "text-brand-500";

  const agentTag = line.agent ? `[${line.agent}]` : "";

  return (
    <li className={`${prefixColor} leading-snug`}>
      <span className="text-brand-900/60">{agentTag}</span> {line.text}
      {line.type === "review" && typeof line.score === "number" && (
        <span
          className={`ml-1 font-bold ${
            line.passed ? "text-emerald-700" : "text-accent-700"
          }`}
        >
          ({line.score}/10)
        </span>
      )}
    </li>
  );
}
