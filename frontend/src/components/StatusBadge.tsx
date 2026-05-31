import type { TaskStatus } from "../types";

// 任务状态 → 文案 + 颜色
// 颜色沿状态机推进"冷 → 热 → 绿色" 的直觉：
//   pending（灰）→ researching/writing/reviewing（蓝）→ awaiting_approval（橙）
//   approved（绿）/ rejected（红）/ failed（深红）
const STATUS_META: Record<TaskStatus, { label: string; className: string }> = {
  pending: {
    label: "待启动",
    className: "bg-brand-100 text-brand-700 border-brand-100",
  },
  researching: {
    label: "调研中",
    className: "bg-sky-100 text-sky-700 border-sky-200",
  },
  writing: {
    label: "撰写中",
    className: "bg-indigo-100 text-indigo-700 border-indigo-200",
  },
  reviewing: {
    label: "审核中",
    className: "bg-purple-100 text-purple-700 border-purple-200",
  },
  awaiting_approval: {
    label: "待人工审批",
    className: "bg-accent-500/10 text-accent-600 border-accent-500/30",
  },
  approved: {
    label: "已通过",
    className: "bg-emerald-100 text-emerald-700 border-emerald-200",
  },
  rejected: {
    label: "已拒绝",
    className: "bg-rose-100 text-rose-700 border-rose-200",
  },
  failed: {
    label: "失败",
    className: "bg-red-100 text-red-700 border-red-200",
  },
};

export default function StatusBadge({ status }: { status: TaskStatus }) {
  const meta = STATUS_META[status] ?? {
    label: status,
    className: "bg-brand-100 text-brand-700 border-brand-100",
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-full border text-xs font-medium ${meta.className}`}
    >
      {meta.label}
    </span>
  );
}

// 平台徽章（简化版）
const PLATFORM_LABEL: Record<string, string> = {
  wechat: "公众号",
  xiaohongshu: "小红书",
  zhihu: "知乎",
  weibo: "微博",
};

export function PlatformBadge({ platform }: { platform: string }) {
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded-md bg-brand-700/5 text-brand-700 border border-brand-100 text-xs">
      {PLATFORM_LABEL[platform] ?? platform}
    </span>
  );
}
