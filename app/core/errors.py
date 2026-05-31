"""
项目级异常树（Day 16：错误分类）
================================

底层逻辑：
    - LLM 原生异常（openai.APITimeoutError / httpx.ReadTimeout / anthropic.APIError）
      带的是「网络/协议」语义，节点层不应该直接 except 它们
    - 先在 core.errors 定义**业务语义异常**，再在 retry / 节点层把底层异常**映射**过来
    - 分类核心：retryable 属性决定是否触发自动重试，其他都是元信息（error_type 用于埋点）

异常树：
    AgentError
    ├── LLMError
    │   ├── LLMTimeout         (retryable=True)   — 超时/连接失败
    │   ├── LLMRateLimited     (retryable=True)   — 429，需指数退避
    │   ├── LLMInvalidResponse (retryable=False)  — JSON 解析失败 / 空响应
    │   └── LLMAuthError       (retryable=False)  — 401/403 立即失败
    ├── MCPError
    │   ├── MCPUnavailable     (retryable=True)   — 子进程挂了 / 连接断
    │   └── MCPToolError       (retryable=False)  — 工具业务异常
    ├── DBError
    │   └── DBLocked           (retryable=True)   — SQLite 锁（并发触发）
    ├── NetFlaky               (retryable=True)   — 泛化网络抖动（兜底）
    └── CircuitOpen            (retryable=False)  — 熔断中，快速失败

面试话术：
    Q: 为什么自定义异常树，不直接 except 原生异常？
    A: 三层好处：
       1. 业务语义分层 —— 节点只关心「能不能重试」「是哪类故障」，不关心底层是 openai 还是 anthropic
       2. 埋点统一 —— error_type 字段直接落 agent_runs 表，Langfuse 追踪能画清故障分布
       3. 换技术栈无痛 —— LLM 从 OpenAI 切 Anthropic 时，只改 retry.py 的映射表，节点代码零改动
"""
from __future__ import annotations


# ============================================================
# 基类
# ============================================================

class AgentError(Exception):
    """项目级异常基类。

    所有业务异常都继承自它，方便上游统一 catch。

    Attributes:
        retryable: 是否可重试（决定 tenacity 是否抓取）
        error_type: 给 agent_runs.error_type 字段的稳定字符串标识
        original: 原始底层异常（保留 stack trace 供排查）
    """

    retryable: bool = False
    error_type: str = "agent_error"

    def __init__(self, message: str, *, original: Exception | None = None) -> None:
        super().__init__(message)
        self.original = original

    def __str__(self) -> str:
        base = super().__str__()
        if self.original is not None:
            return f"{base} (caused by {type(self.original).__name__}: {self.original})"
        return base


# ============================================================
# LLM 分支
# ============================================================

class LLMError(AgentError):
    error_type = "llm_error"


class LLMTimeout(LLMError):
    """LLM 调用超时 / 连接失败。可重试。"""
    retryable = True
    error_type = "llm_timeout"


class LLMRateLimited(LLMError):
    """LLM 限流（HTTP 429）。可重试，但需要更长的退避。"""
    retryable = True
    error_type = "llm_rate_limited"


class LLMInvalidResponse(LLMError):
    """LLM 返回格式不符合预期（JSON 解析失败 / 空响应 / 字段缺失）。

    不可重试 —— LLM 同一输入短期内大概率再次失败，重试浪费 token。
    上层应走降级逻辑或返回 fallback。
    """
    retryable = False
    error_type = "llm_invalid_response"


class LLMAuthError(LLMError):
    """LLM 鉴权失败（401/403）。不可重试，立即失败。"""
    retryable = False
    error_type = "llm_auth_error"


# ============================================================
# MCP 分支
# ============================================================

class MCPError(AgentError):
    error_type = "mcp_error"


class MCPUnavailable(MCPError):
    """MCP 子进程未启动 / stdio 管道断了。可重试（会触发懒加载重连）。"""
    retryable = True
    error_type = "mcp_unavailable"


class MCPToolError(MCPError):
    """MCP 工具内部抛异常（如 Tavily 配额用完）。不可重试，走降级。"""
    retryable = False
    error_type = "mcp_tool_error"


# ============================================================
# 数据库分支
# ============================================================

class DBError(AgentError):
    error_type = "db_error"


class DBLocked(DBError):
    """SQLite/Postgres 锁等待超时。可重试，短退避即可。"""
    retryable = True
    error_type = "db_locked"


# ============================================================
# 网络兜底 + 熔断
# ============================================================

class NetFlaky(AgentError):
    """泛化的网络抖动（DNS / 连接重置 / 5xx）。兜底可重试类别。"""
    retryable = True
    error_type = "net_flaky"


class CircuitOpen(AgentError):
    """熔断器处于 OPEN 状态，直接拒绝请求（快速失败）。"""
    retryable = False
    error_type = "circuit_open"
