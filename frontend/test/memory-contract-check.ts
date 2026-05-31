import assert from "node:assert/strict";

import type {
  AgentMemory,
  AgentMemoryCreateRequest,
  ApproveRequest,
} from "../src/types.ts";

const createReq: AgentMemoryCreateRequest = {
  platform: "wechat",
  kind: "feedback_rule",
  content: "开头用具体数据",
};

const approveReq: ApproveRequest = {
  approved: false,
  feedback: "结尾要有行动建议",
  save_to_memory: true,
};

const memory: AgentMemory = {
  id: 1,
  platform: "wechat",
  kind: "feedback_rule",
  content: "开头用具体数据",
  source: "manual",
  task_id: null,
  enabled: true,
  synced_at: null,
  created_at: "2026-04-25T00:00:00",
  updated_at: "2026-04-25T00:00:00",
};

assert.equal(createReq.kind, "feedback_rule");
assert.equal(approveReq.save_to_memory, true);
assert.equal(memory.enabled, true);

console.log("memory contract ok");
