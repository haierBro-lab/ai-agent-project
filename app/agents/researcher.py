"""
Research Agent —— 调研搜索（Day 16：并发工具调用 + 重试 + 降级）
==================================================================

Day 12 旧版：只靠 LLM 自身知识生成调研报告（会有 knowledge cutoff 问题）
Day 14 版本：ReAct agent 串行调用 web_search + knowledge_search + LLM 思考
             缺点：3-4 次 LLM 交互（plan → tool → observe → answer），耗时高
Day 16 升级：
    - 用 asyncio.gather **并发**调用 web_search + knowledge_search（节省 ≈ 50% 工具耗时）
    - 合成阶段只 1 次 LLM 调用（LLM 收到两路工具结果后直接产出报告）
    - 工具失败容忍：gather 允许单个工具失败（return_exceptions=True）
    - 全链路包 llm_call_with_retry / mcp_call_with_retry 装饰器，区分可重试/立即失败
    - 仍保留降级路径：两个工具全挂 + LLM 不可用 → 返回占位报告

关键取舍：
    - 模块级单例 client：MCP stdio 连接复用，避免每次节点调用都启动子进程
    - gather 用 return_exceptions=True：单路失败不拖累另一路
    - LLM 合成阶段的 prompt 显式告诉模型「哪路工具失败了」，让它调整语气

面试话术：
    Q: 放弃 ReAct 不会损失灵活性吗？
    A: 对**固定流程**的 Agent（调研-写作-审核），ReAct 是过度设计。
       ReAct 的价值在于「LLM 自主决定用什么工具」——但我们的 researcher 每次就这两个工具，
       让 LLM 自主决策反而增加不确定性（可能只调一个、可能死循环）。
       固定并发 + 单次合成，更可控、更快、更省 token。
    Q: 那什么时候该用 ReAct？
    A: 工具多且动态（10+ 工具）、调用次数不确定（需要多轮迭代）、
       或者用户的 query 本身需要多步推理时。我们 researcher 都不满足这些条件。
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.agents.state import AgentState
from app.core.errors import LLMError, MCPError, MCPUnavailable
from app.core.retry import RetryStats, llm_call_with_retry, mcp_call_with_retry, map_mcp_exception, run_with_llm_retry


# ---- LLM 实例 ----
research_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

# ---- MCP 客户端配置 ----
# 用 sys.executable 是为了在 Windows 虚拟环境里也能正确拉起子进程
import sys
_PYTHON = sys.executable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]     # .../ai-agent-project/

MCP_SERVERS: dict[str, dict] = {
    "web_search": {
        "command": _PYTHON,
        "args": ["-m", "app.mcp.web_search"],
        "cwd": str(_PROJECT_ROOT),
        "transport": "stdio",
    },
    "rag": {
        "command": _PYTHON,
        "args": ["-m", "app.mcp.rag_server"],
        "cwd": str(_PROJECT_ROOT),
        "transport": "stdio",
    },
}

# ---- 模块级单例：懒加载 MCP client + 工具列表 ----
_mcp_client: MultiServerMCPClient | None = None
_mcp_tools: list | None = None
_mcp_lock = asyncio.Lock()
TOOL_CALL_TIMEOUT_SECONDS = float(os.getenv("RESEARCH_TOOL_TIMEOUT_SECONDS", "20"))


async def _get_mcp_tools() -> list:
    """懒加载 MCP 工具列表。失败时抛异常，由调用方决定降级策略。"""
    global _mcp_client, _mcp_tools
    async with _mcp_lock:
        # 如果已经加载过，直接返回
        if _mcp_tools is not None:
            return _mcp_tools
        _mcp_client = MultiServerMCPClient(MCP_SERVERS)
        _mcp_tools = await _mcp_client.get_tools()
        return _mcp_tools


# ---- System Prompt ----
RESEARCH_SYSTEM_PROMPT = """你是一个专业的内容调研助手。

你将收到两路并发调研结果：
1. 【web_search】来自实时网络搜索的行业资讯、数据、案例
2. 【knowledge_search】来自项目内部学习笔记的知识积累

## 你的任务

综合两路信息，生成结构化调研报告。

## 报告结构（必须包含）

### 1. 主题概述
背景 + 当前热度（引用搜索结果佐证）

### 2. 核心观点（3-5 个）
每个观点附论据 + 来源

### 3. 关键数据与案例
具体数字、行业案例、用户故事（标注 URL 来源）

### 4. 目标受众分析
读者画像 + 痛点 + 需求

### 5. 内容角度建议
2-3 个切入角度

## 注意事项
- 引用 web_search 结果时标注 URL
- 引用 knowledge_search 结果时标注来源文件（例：day05-langgraph-core/README.md）
- 如果某一路工具失败，显式标注「该路数据缺失」并继续基于另一路作答
- 优先使用搜索到的真实信息，不要全靠自己编
"""


# ============================================================
# 工具直调：并发调用 web_search + knowledge_search
# ============================================================

@mcp_call_with_retry(max_attempts=2, wait_seconds=1.5)
async def _call_tool(tool, args: dict) -> str:
    """通用 MCP 工具调用（带重连重试）。"""
    result = await tool.ainvoke(args)
    # 不同工具返回类型可能是 str / dict / list，统一转字符串
    if isinstance(result, str):
        return result
    return str(result)


async def _call_tool_with_timeout(tool, args: dict) -> str:
    """Call one MCP tool without letting it block the whole research node."""
    return await asyncio.wait_for(
        _call_tool(tool, args),
        timeout=TOOL_CALL_TIMEOUT_SECONDS,
    )


async def _parallel_search(
    topic: str,
    *,
    use_web_search: bool = True,
    use_knowledge_search: bool = True,
) -> tuple[str, str]:
    """并发调用 web_search + knowledge_search。

    Returns:
        (web_result, kb_result)，单路失败时对应位置是占位字符串

    asyncio.gather 用 return_exceptions=True 的原因：
        默认情况下 gather 任何一个 coroutine 抛异常都会立即传播，
        剩下的 coroutine 会被 cancel——这不是我们想要的。
        我们要的是「两路各自跑，谁挂了谁单独降级」。
    """
    if not use_web_search and not use_knowledge_search:
        return (
            "【用户未启用 web_search，该路数据缺失】",
            "【用户未启用 knowledge_search，该路数据缺失】",
        )

    tools = await _get_mcp_tools()
    tool_map = {t.name: t for t in tools}

    web_tool = tool_map.get("web_search")
    kb_tool = tool_map.get("knowledge_search")

    # 防御：工具未加载完整
    if (use_web_search and web_tool is None) or (use_knowledge_search and kb_tool is None):
        raise MCPUnavailable(
            f"必需工具缺失：web_search={web_tool is not None}, knowledge_search={kb_tool is not None}"
        )

    # 并发发射
    if use_web_search:
        web_coro = _call_tool_with_timeout(web_tool, {"query": topic, "max_results": 5})
    else:
        web_coro = asyncio.sleep(0, result="【用户未启用 web_search，该路数据缺失】")

    if use_knowledge_search:
        kb_coro = _call_tool_with_timeout(kb_tool, {"query": topic})
    else:
        kb_coro = asyncio.sleep(0, result="【用户未启用 knowledge_search，该路数据缺失】")

    results = await asyncio.gather(web_coro, kb_coro, return_exceptions=True)

    web_result: str
    kb_result: str

    if isinstance(results[0], Exception):
        print(f"[researcher] web_search 路径失败：{type(results[0]).__name__}: {results[0]}")
        web_result = "【web_search 数据获取失败，该路数据缺失】"
    else:
        web_result = results[0]

    if isinstance(results[1], Exception):
        print(f"[researcher] knowledge_search 路径失败：{type(results[1]).__name__}: {results[1]}")
        kb_result = "【knowledge_search 数据获取失败，该路数据缺失】"
    else:
        kb_result = results[1]

    # 用户主动关闭两路检索时，后续合成阶段仍可走纯 LLM；非主动关闭的双路失败才触发降级路径。
    if (
        (use_web_search or use_knowledge_search)
        and "数据缺失" in web_result
        and "数据缺失" in kb_result
    ):
        raise MCPUnavailable("web_search 和 knowledge_search 两路均失败")

    return web_result, kb_result


# ============================================================
# LLM 合成：拿到两路工具结果后，1 次调用产出报告
# ============================================================

async def _synthesize_research_report(
    topic: str, platform: str, requirements: str,
    web_result: str, kb_result: str,
    stats: RetryStats,
) -> str:
    """1 次 LLM 调用合成最终报告（带重试 + 统计）。"""
    user_prompt = f"""请根据以下两路工具结果，对主题「{topic}」产出完整调研报告。

**主题**：{topic}
**目标平台**：{platform}
**额外要求**：{requirements}

## 【web_search 结果】
{web_result}

## 【knowledge_search 结果】
{kb_result}

请严格按 System Prompt 中的报告结构输出。"""

    messages = [
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]
    response = await run_with_llm_retry(
        lambda: research_llm.ainvoke(messages),
        stats=stats, max_attempts=3, base_wait=1.0, max_wait=15.0,
    )
    return response.content if hasattr(response, "content") else str(response)


async def _research_fallback(
    topic: str, platform: str, requirements: str, stats: RetryStats,
) -> str:
    """降级路径：MCP 全挂 → 纯 LLM 模式（带重试 + 统计）"""
    user_prompt = f"""请对以下主题进行调研：

**主题**：{topic}
**目标平台**：{platform}
**额外要求**：{requirements}

⚠️ 注意：当前 MCP 工具不可用，仅基于你的内部知识作答，显式标注「信息可能过时」。
请生成一份完整的调研报告。"""
    messages = [
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]
    response = await run_with_llm_retry(
        lambda: research_llm.ainvoke(messages),
        stats=stats, max_attempts=2, base_wait=1.0, max_wait=10.0,
    )
    return response.content if hasattr(response, "content") else str(response)


async def research_node(state: AgentState) -> dict:
    """Research Agent 节点函数（Day 16：并发工具 + 重试 + 降级 + 埋点）

    执行顺序：
        1. 并发调 web_search + knowledge_search（gather 容忍单路失败）
        2. LLM 合成报告（1 次 LLM 调用，不再走 ReAct 多轮）
        3. 全链路任意层异常都兜底到纯 LLM 降级（最后一根稻草）
        4. 把执行统计（status / retry_count / error_type / degraded）写入 execution_meta
    """
    topic = state["topic"]
    platform = state["platform"]
    requirements = state.get("requirements", "无特殊要求")
    use_web_search = state.get("use_web_search", True)
    use_knowledge_search = state.get("use_knowledge_search", True)

    stats = RetryStats()
    start_ts = time.time()
    degraded = False
    error_type: str | None = None

    try:
        web_result, kb_result = await _parallel_search(
            topic,
            use_web_search=use_web_search,
            use_knowledge_search=use_knowledge_search,
        )
        content = await _synthesize_research_report(
            topic, platform, requirements, web_result, kb_result, stats,
        )
    except MCPError as mcp_exc:
        # MCP 全挂：降级纯 LLM
        print(f"[research_node] MCP 路径失败（{mcp_exc.error_type}），降级到纯 LLM：{mcp_exc}")
        degraded = True
        error_type = mcp_exc.error_type
        try:
            content = await _research_fallback(topic, platform, requirements, stats)
        except LLMError as llm_exc:
            print(f"[research_node] 纯 LLM 降级也失败（{llm_exc.error_type}）：{llm_exc}")
            error_type = llm_exc.error_type
            content = (
                f"[调研失败降级稿] 主题：{topic}\n\n"
                f"当前 MCP 工具和 LLM 服务均不可用，无法完成调研。"
                f"请稍后重试或人工介入。"
            )
    except LLMError as llm_exc:
        # 合成阶段 LLM 挂了：退回纯 LLM 兜底（不带 MCP 结果）
        print(f"[research_node] 合成 LLM 失败（{llm_exc.error_type}），走纯 LLM 降级")
        degraded = True
        error_type = llm_exc.error_type
        try:
            content = await _research_fallback(topic, platform, requirements, stats)
        except LLMError as llm_exc2:
            error_type = llm_exc2.error_type
            content = f"[调研失败降级稿] LLM 服务暂时不可用，主题：{topic}"

    duration_ms = int((time.time() - start_ts) * 1000)
    if degraded:
        status = "degraded"
    elif stats.retry_count > 0:
        status = "retried"
    else:
        status = "success"

    return {
        "research_data": content,
        "current_agent": "researcher",
        "messages": [HumanMessage(content=f"[research] 完成调研 字数 {len(content)} status={status}")],
        "execution_meta": [{
            "agent": "researcher",
            "status": status,
            "error_type": error_type,
            "retry_count": stats.retry_count,
            "duration_ms": duration_ms,
            "degraded": degraded,
            "input_summary": f"主题：{topic}，平台：{platform}"[:500],
            "output_summary": content[:200],
        }],
    }
