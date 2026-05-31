import type {
  BreakerApiSnapshot,
  BreakerSnapshot,
  OpsHealth,
  OpsHealthResponse,
} from "./types";

function normalizeBreakerSnapshot(snapshot: BreakerApiSnapshot): BreakerSnapshot {
  return {
    state: snapshot.state.toUpperCase() as BreakerSnapshot["state"],
    failure_count: snapshot.consecutive_failures,
    last_failure_at: snapshot.opened_at,
    opened_at: snapshot.opened_at,
  };
}

export function normalizeOpsHealth(payload: OpsHealthResponse): OpsHealth {
  return {
    llm_breaker: normalizeBreakerSnapshot(payload.llm),
    mcp_breaker: normalizeBreakerSnapshot(payload.mcp),
    task_semaphore: {
      max: payload.max_concurrent_tasks,
      locked: payload.task_semaphore_locked,
      available: payload.task_semaphore_locked ? 0 : payload.max_concurrent_tasks,
    },
  };
}
