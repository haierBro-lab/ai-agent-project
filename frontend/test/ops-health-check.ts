import assert from "node:assert/strict";

import { normalizeOpsHealth } from "../src/opsHealth.ts";

const normalized = normalizeOpsHealth({
  llm: {
    name: "llm",
    state: "closed",
    consecutive_failures: 2,
    threshold: 5,
    opened_at: 1710000100,
  },
  mcp: {
    name: "mcp",
    state: "open",
    consecutive_failures: 3,
    threshold: 3,
    opened_at: 1710000200,
  },
  task_semaphore_locked: true,
  max_concurrent_tasks: 5,
});

assert.deepEqual(normalized, {
  llm_breaker: {
    state: "CLOSED",
    failure_count: 2,
    last_failure_at: 1710000100,
    opened_at: 1710000100,
  },
  mcp_breaker: {
    state: "OPEN",
    failure_count: 3,
    last_failure_at: 1710000200,
    opened_at: 1710000200,
  },
  task_semaphore: {
    max: 5,
    locked: true,
    available: 0,
  },
});

console.log("ops health normalization ok");
