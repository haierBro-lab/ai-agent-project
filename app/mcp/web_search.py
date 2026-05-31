"""
Web 搜索 MCP Server（生产版）
================================

职责：
    把 Web 搜索能力通过 MCP 协议暴露成独立服务，供 Research Agent 调用。
    对比 Day 09 学习版（web_search_mcp_server_01.py），本文件做了工程化收敛：
        - 去掉 demo 外壳，只保留生产路径
        - 统一 search 接口 + Tavily → DuckDuckGo 自动降级
        - 可直接 `python -m app.mcp.web_search` 启动 stdio server

为什么用 MCP 而不是直接 import：
    - 工具服务化，Server 可独立升级（如切换 Serper/Bing）不影响 Agent 代码
    - 跨框架复用（LangGraph / Claude Desktop / 任意 MCP Client 都能用）
    - 符合 Anthropic 2024-11 发布的标准协议，面试讲得通

启动方式：
    python -m app.mcp.web_search
"""
from __future__ import annotations

import os
import sys
import json
from typing import Literal

from pydantic import Field
from mcp.server.fastmcp import FastMCP

# Windows GBK 终端兼容 UTF-8（Day 08 踩过的坑）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# 加载 .env（项目根或上级目录）
from app.config import OPENAI_API_KEY  # noqa: F401  触发 .env 加载

TAVILY_API_KEY: str | None = os.getenv("TAVILY_API_KEY")

# --------------- 后端选择 + 客户端初始化 ---------------
# 优先 Tavily（专为 LLM/RAG 优化），否则降级到 DuckDuckGo（无需 Key）
_tavily_client = None
if TAVILY_API_KEY:
    from tavily import TavilyClient
    _tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

_backend: Literal["tavily", "duckduckgo"] = "tavily" if _tavily_client else "duckduckgo"
print(f"[web_search MCP] backend={_backend}", file=sys.stderr)

# --------------- MCP Server 实例 ---------------
mcp = FastMCP("web-search-server")


@mcp.tool()
def web_search(
    query: str = Field(description="搜索关键词或自然语言问题"),
    max_results: int = Field(default=5, description="返回结果数量 1-10"),
    search_type: Literal["web", "news"] = Field(
        default="web",
        description="搜索类型：web 通用 / news 新闻（news 强制走 DDG，Tavily 没有专门 news API）",
    ),
) -> str:
    """
    通用网络搜索工具。自动选择 Tavily（优先）或 DuckDuckGo（降级）。
    返回格式化文本，包含摘要 + 来源 URL，供 LLM 直接引用。
    """
    try:
        # Tavily 路径（web 搜索优先）
        if _tavily_client and search_type == "web":
            response = _tavily_client.search(
                query=query,
                max_results=max_results,
                include_answer=True,
            )
            parts = [f"[Tavily] 查询：{query}"]
            if response.get("answer"):
                parts.append(f"\nAI 摘要：{response['answer']}\n")
            parts.append(f"详细来源（共 {len(response.get('results', []))} 条）：")
            for i, r in enumerate(response.get("results", []), 1):
                parts.append(
                    f"[{i}] {r.get('title', '无标题')}\n"
                    f"    {r.get('content', '')[:280]}\n"
                    f"    URL: {r.get('url', '')}\n"
                    f"    相关性: {r.get('score', 0):.2f}"
                )
            return "\n".join(parts)

        # DuckDuckGo 路径（news / 降级）
        from ddgs import DDGS
        with DDGS() as ddgs:
            if search_type == "news":
                results = list(ddgs.news(query, max_results=max_results))
                header = f"[DDG-News] 查询：{query}\n共 {len(results)} 条"
                items = [
                    f"[{i}] {r.get('title', '')}\n"
                    f"    {r.get('body', '')[:250]}\n"
                    f"    来源：{r.get('source', '')} | {r.get('url', '')}\n"
                    f"    时间：{r.get('date', '')}"
                    for i, r in enumerate(results, 1)
                ]
            else:
                results = list(ddgs.text(query, max_results=max_results))
                header = f"[DDG] 查询：{query}\n共 {len(results)} 条"
                items = [
                    f"[{i}] {r.get('title', '')}\n"
                    f"    {r.get('body', '')[:250]}\n"
                    f"    URL: {r.get('href', '')}"
                    for i, r in enumerate(results, 1)
                ]
        return "\n\n".join([header, *items]) if items else f"未找到关于 '{query}' 的结果"

    except Exception as e:
        return f"搜索失败：{type(e).__name__}: {e}"


@mcp.resource("search://backend-status")
def backend_status() -> str:
    """当前搜索 Backend 状态，便于运维排查"""
    return json.dumps(
        {
            "backend": _backend,
            "tavily_available": _tavily_client is not None,
            "duckduckgo_available": True,
        },
        ensure_ascii=False,
    )


def main() -> None:
    """入口：以 stdio 模式运行 MCP Server"""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
