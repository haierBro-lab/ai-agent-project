"""
Langfuse 最小闭环 smoke（Day 17 补丁）
========================================

底层逻辑：
    端到端验收 Day 17 的 Langfuse 可观测性抓手，需要 Cloud UI 里能**真实看到**：
      1) 一个 trace（有业务元数据：session / tags / user_id）
      2) 附着在该 trace 上的 Ragas 分数

    本项目的 LangGraph workflow 依赖 Day 14 的 web_search MCP，目前 ddgs 在某
    些引擎上会协程挂起（Day 14 遗留问题，非 Day 17 范畴）。为了不被上游卡点
    阻塞 Day 17 验收，写这个**最小胶水脚本**：用 LangChain + Langfuse handler
    跑一次真实 ChatOpenAI 调用，生成可验证的 trace，并把 Ragas 分数挂上去。

    这就是「颗粒度」——把可观测性验收和 Agent 业务解耦，独立 demo。

运行：
    cd D:/ai_project2/agent-learning/ai-agent-project
    ./.venv/Scripts/python.exe scripts/langfuse_smoke.py

验收：
    1. 控制台打印 trace_id（如 2c26b46b...）
    2. 打开 https://cloud.langfuse.com → 项目 → Traces，按 task_id:99 过滤
    3. 看到 trace 详情 + scores 面板里 faithfulness/answer_relevancy 两条
"""
from __future__ import annotations

import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app import config
from app.core import tracing


SMOKE_TASK_ID = 99  # 固定 id 便于反复演示，不占用真实 task


def run_chat_with_trace() -> str | None:
    """
    跑一次 ChatOpenAI 调用，让 Langfuse handler 自动捕获成 trace。

    :return: 生成的 trace_id（seed 化）；Langfuse 不可用时返回 None
    """
    cfg = tracing.build_callback_config(
        str(SMOKE_TASK_ID),
        extra_tags=["day17-smoke", "manual-demo"],
    )
    trace_id = cfg["metadata"].get("langfuse_trace_id")

    callbacks = cfg.get("callbacks") or []
    if not callbacks:
        print("[smoke] Langfuse 未启用（缺 key 或网络不通），跳过 trace 生成")
        return None

    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0.2,
    )
    msgs = [
        SystemMessage(content="你是一个内容运营助手，用 2-3 句话回答。"),
        HumanMessage(content="请用一句话总结 2026 年 AI Agent 的三个趋势。"),
    ]
    print(f"[smoke] 触发 ChatOpenAI 调用，trace_id={trace_id}")
    resp = llm.invoke(msgs, config={"callbacks": callbacks, "metadata": cfg["metadata"]})
    print(f"[smoke] LLM 响应：{resp.content[:120]}...")
    return trace_id


def push_fake_scores(trace_id: str) -> int:
    """把两条示例 Ragas 分数挂到上面那个 trace 上，验证写入路径。"""
    pushed = 0
    for name, value, comment in [
        ("faithfulness", 0.83, "smoke demo score"),
        ("answer_relevancy", 0.91, "smoke demo score"),
    ]:
        if tracing.record_quality_score(trace_id, name, value, comment=comment):
            pushed += 1
    tracing.flush()
    return pushed


def main() -> int:
    if not tracing.is_available():
        print("[smoke] Langfuse 不可用，退出（检查 LANGFUSE_HOST / 公私钥 / 网络）")
        return 1

    trace_id = run_chat_with_trace()
    if trace_id is None:
        return 1

    pushed = push_fake_scores(trace_id)
    print(f"[smoke] 已写入 {pushed} 条 score 到 trace {trace_id}")
    print(f"[smoke] 打开 {config.LANGFUSE_HOST} → Traces，搜 tag task_id:{SMOKE_TASK_ID} 查看")
    return 0


if __name__ == "__main__":
    sys.exit(main())
