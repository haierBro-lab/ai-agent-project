import type { InterruptPayload, TaskDetail } from "./types";

export interface PersistedContentSection {
  kind: "final" | "draft" | "research";
  title: string;
  content: string;
}

export function restoreInterruptPayload(
  task: TaskDetail,
  liveInterrupt: InterruptPayload | null
): InterruptPayload | null {
  if (liveInterrupt) return liveInterrupt;
  if (task.status !== "awaiting_approval" || !task.article) return null;

  return {
    task_id: task.id,
    topic: task.topic,
    platform: task.platform,
    draft: task.article.draft ?? "",
    review_score: task.article.review_score ?? 0,
    review_feedback: task.article.review_feedback ?? "",
    revision_count: task.article.revision_count ?? 0,
  };
}

export function getPersistedContentSections(
  task: TaskDetail
): PersistedContentSection[] {
  if (!task.article) return [];

  const sections: PersistedContentSection[] = [];

  if (task.article.final_content) {
    sections.push({
      kind: "final",
      title: "最终发布稿",
      content: task.article.final_content,
    });
  }

  if (task.article.draft) {
    sections.push({
      kind: "draft",
      title:
        task.status === "awaiting_approval" ? "待审批草稿" : "当前草稿",
      content: task.article.draft,
    });
  }

  if (task.article.research_data) {
    sections.push({
      kind: "research",
      title: "调研摘要",
      content: task.article.research_data,
    });
  }

  return sections;
}
