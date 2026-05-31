import { useCallback, useEffect, useRef, useState } from "react";
import type { BreakerSnapshot, OpsHealth } from "../types";
import { api } from "../api";

// 运维健康页 —— 展示 Day 16 的亮点：CircuitBreaker 三态 + Semaphore 限流
// 默认 3 秒轮询，停留在页面时持续刷新，离开则停止
// 这个页面是"别人简历里看不到"的差异化点：
//   别人只有 "业务 Agent demo"，我们有 "生产级可观测"

export default function OpsHealthPage() {
  const [data, setData] = useState<OpsHealth | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const timerRef = useRef<number | null>(null);

  const load = useCallback(async () => {
    try {
      const d = await api.opsHealth();
      setData(d);
      setError(null);
    } catch {
      setError("无法加载运维数据");
    }
  }, []);

  useEffect(() => {
    load();
    if (!autoRefresh) return;
    timerRef.current = window.setInterval(load, 3000);
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, [load, autoRefresh]);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold text-brand-900">
            运维健康快照
          </h1>
          <p className="text-sm text-brand-500 mt-1">
            Day 16 交付：业务语义异常树 + tenacity 重试 + CircuitBreaker 三态机 + 全局 Semaphore
          </p>
        </div>
        <label className="flex items-center gap-2 text-sm text-brand-700 cursor-pointer">
          <input
            type="checkbox"
            checked={autoRefresh}
            onChange={(e) => setAutoRefresh(e.target.checked)}
            className="w-4 h-4 accent-accent-500"
          />
          每 3 秒自动刷新
        </label>
      </div>

      {error && (
        <div className="px-3 py-2 bg-rose-50 border border-rose-200 text-rose-700 text-sm rounded-md">
          {error}
        </div>
      )}

      {data ? (
        <>
          {/* 熔断器两个并排 */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <BreakerCard name="LLM Breaker" snap={data.llm_breaker} />
            <BreakerCard name="MCP Breaker" snap={data.mcp_breaker} />
          </div>

          {/* Semaphore */}
          <div className="bg-white border border-brand-100 rounded-lg p-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-semibold text-brand-900">Task Semaphore</h3>
              <span className="text-xs text-brand-500">
                全局并发限流 · 守在 <code>/run</code> 入口
              </span>
            </div>
            <div className="flex items-center gap-6">
              <div>
                <div className="text-xs text-brand-500">最大并发</div>
                <div className="text-2xl font-mono text-brand-900">
                  {data.task_semaphore.max}
                </div>
              </div>
              <div>
                <div className="text-xs text-brand-500">当前被占用</div>
                <div
                  className={`text-2xl font-mono ${
                    data.task_semaphore.locked
                      ? "text-accent-600"
                      : "text-emerald-600"
                  }`}
                >
                  {data.task_semaphore.locked ? "是" : "否"}
                </div>
              </div>
              {typeof data.task_semaphore.available === "number" && (
                <div>
                  <div className="text-xs text-brand-500">可用槽位</div>
                  <div className="text-2xl font-mono text-brand-900">
                    {data.task_semaphore.available}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 技术说明 */}
          <div className="bg-brand-900 text-brand-100 rounded-lg p-5">
            <h3 className="text-white font-semibold mb-2 text-sm">
              面试讲法（30 秒版）
            </h3>
            <p className="text-xs leading-relaxed">
              CircuitBreaker 用 <code className="text-accent-500">asyncio.Lock</code> 保护三态机（CLOSED/OPEN/HALF_OPEN）。
              连续失败达阈值（5 次）进入 OPEN，冷却 30s 后只放一个探测请求进 HALF_OPEN，成功回 CLOSED、失败回 OPEN。
              这套避免"雪崩"：下游真挂了就快速失败，不让每个请求都去等 timeout。
              Semaphore 不是放在 researcher 节点里（那是"内部并行"），而是守在 <code className="text-accent-500">/run</code> 入口做"外部限流"——
              10 个用户同时创建任务也只有 5 个并发进工作流。
            </p>
          </div>
        </>
      ) : (
        <div className="py-12 text-center text-brand-500 text-sm">
          加载中...
        </div>
      )}
    </div>
  );
}

function BreakerCard({
  name,
  snap,
}: {
  name: string;
  snap: BreakerSnapshot;
}) {
  const stateColor =
    snap.state === "CLOSED"
      ? "bg-emerald-100 text-emerald-700 border-emerald-200"
      : snap.state === "OPEN"
      ? "bg-rose-100 text-rose-700 border-rose-200"
      : "bg-amber-100 text-amber-700 border-amber-200";

  return (
    <div className="bg-white border border-brand-100 rounded-lg p-5">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-brand-900">{name}</h3>
        <span
          className={`px-2 py-0.5 rounded-full border text-xs font-mono ${stateColor}`}
        >
          {snap.state}
        </span>
      </div>
      <dl className="text-xs space-y-1.5">
        <Row k="连续失败次数" v={snap.failure_count} />
        <Row k="最近失败时间" v={formatTs(snap.last_failure_at)} />
        <Row k="OPEN 起始时间" v={formatTs(snap.opened_at)} />
      </dl>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string | number }) {
  return (
    <div className="flex justify-between border-b border-brand-100 py-1 last:border-0">
      <dt className="text-brand-500">{k}</dt>
      <dd className="font-mono text-brand-900">{v}</dd>
    </div>
  );
}

function formatTs(ts: number | null | undefined): string {
  if (!ts) return "-";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString();
}
