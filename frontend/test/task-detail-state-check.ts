import assert from "node:assert/strict";

import {
  getPersistedContentSections,
  restoreInterruptPayload,
} from "../src/taskDetailState.ts";
import type { TaskDetail } from "../src/types.ts";

const awaitingApprovalTask: TaskDetail = {
  id: 42,
  topic: "AI Agent 调试指南",
  platform: "wechat",
  requirements: "300字",
  status: "awaiting_approval",
  created_at: "2026-04-21T10:00:00",
  updated_at: "2026-04-21T10:05:00",
  article: {
    id: 7,
    research_data: "调研摘要",
    draft: "待审批草稿",
    final_content: null,
    review_score: 8,
    review_feedback: "{\"summary\":\"ok\"}",
    revision_count: 1,
  },
  agent_runs: [],
};

const restored = restoreInterruptPayload(awaitingApprovalTask, null);

assert.deepEqual(restored, {
  task_id: 42,
  topic: "AI Agent 调试指南",
  platform: "wechat",
  draft: "待审批草稿",
  review_score: 8,
  review_feedback: "{\"summary\":\"ok\"}",
  revision_count: 1,
});

assert.deepEqual(
  getPersistedContentSections(awaitingApprovalTask).map((section) => section.kind),
  ["draft", "research"]
);

console.log("task detail persisted state ok");
