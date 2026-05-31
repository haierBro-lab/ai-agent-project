import asyncio


class _FakeTool:
    def __init__(self, name: str, delay: float, result: str):
        self.name = name
        self.delay = delay
        self.result = result

    async def ainvoke(self, _args):
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.result


def test_parallel_search_marks_slow_knowledge_search_missing(monkeypatch):
    from app.agents import researcher

    async def fake_get_tools():
        return [
            _FakeTool("web_search", 0, "web-ok"),
            _FakeTool("knowledge_search", 0.05, "kb-too-late"),
        ]

    monkeypatch.setattr(researcher, "_get_mcp_tools", fake_get_tools)
    monkeypatch.setattr(researcher, "TOOL_CALL_TIMEOUT_SECONDS", 0.01, raising=False)

    web_result, kb_result = asyncio.run(researcher._parallel_search("topic"))

    assert web_result == "web-ok"
    assert "knowledge_search 数据获取失败" in kb_result


def test_parallel_search_skips_unselected_knowledge_search(monkeypatch):
    from app.agents import researcher

    async def fake_get_tools():
        return [
            _FakeTool("web_search", 0, "web-ok"),
            _FakeTool("knowledge_search", 0, "kb-should-not-run"),
        ]

    monkeypatch.setattr(researcher, "_get_mcp_tools", fake_get_tools)

    web_result, kb_result = asyncio.run(
        researcher._parallel_search(
            "topic",
            use_web_search=True,
            use_knowledge_search=False,
        )
    )

    assert web_result == "web-ok"
    assert "用户未启用 knowledge_search" in kb_result
