"""
Day 14 冒烟测试：验证两个 MCP Server 能通过 MCP 协议启动 + 列出工具。
不跑真实搜索/embedding（省 API 额度），只验证协议握手 + tools/list。
"""
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


async def probe_server(name: str, args: list[str]) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=args, cwd=str(PROJECT_ROOT))
    print(f"\n=== 探测 {name} ===")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            for t in tools.tools:
                desc = (t.description or "").strip().split("\n")[0][:60]
                print(f"  - {t.name}: {desc}")
            resources = await session.list_resources()
            for r in resources.resources:
                print(f"  (resource) {r.uri}")


async def main() -> None:
    await probe_server("web_search", ["-m", "app.mcp.web_search"])
    await probe_server("rag", ["-m", "app.mcp.rag_server"])
    print("\n[OK] 两个 MCP Server 协议握手 + tools/list 正常")


if __name__ == "__main__":
    asyncio.run(main())
