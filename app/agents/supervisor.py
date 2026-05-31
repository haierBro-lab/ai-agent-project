"""
Supervisor 路由 —— 条件边决策函数
==================================

职责：
    根据 Reviewer Agent 的评分和修改次数，决定下一步走向：
        1. 评分 >= 7 → 进入人工审批（END）
        2. 评分 < 7 且修改次数 < 3 → 打回 Writer 修改
        3. 评分 < 7 但修改次数 >= 3 → 强制结束，避免死循环

设计：
    这不是一个 Agent 节点，而是 LangGraph 的条件边函数（conditional_edge）。
    它不调用 LLM，只做规则判断 —— 路由逻辑应该是确定性的，不需要 LLM 介入。

面试要点：
    Q: Supervisor 为什么不用 LLM 做路由？
    A: 路由逻辑是明确的规则（评分阈值 + 修改次数上限），
       用 LLM 反而增加不确定性和延迟。
       LLM 做路由适合动态任务分配（不确定该交给哪个 Agent），
       但评分阈值判断不需要。

    Q: 为什么最多打回 3 次？
    A: 防止 Writer ↔ Reviewer 死循环。
       实际上如果 3 轮都达不到 7 分，说明要么 Prompt 有问题，
       要么主题本身不适合当前模型处理，应该人工介入。
"""
from app.agents.state import AgentState

# ---- 可调参数 ----
PASS_THRESHOLD: int = 7       # 评分 >= 7 视为通过
MAX_REVISIONS: int = 3        # 最多打回修改 3 次


def review_router(state: AgentState) -> str:
    """条件边函数：根据审核结果决定下一步。

    LangGraph conditional_edge 规范：
        - 参数：当前 State
        - 返回：字符串，对应 add_conditional_edges 的 path_map 中的 key

    决策逻辑：
        1. score >= PASS_THRESHOLD → "accepted"（进入审批等待）
        2. revision_count >= MAX_REVISIONS → "max_revisions"（强制结束）
        3. score < PASS_THRESHOLD → "revise"（打回 Writer）

    Args:
        state: 当前工作流状态

    Returns:
        "accepted" | "revise" | "max_revisions"
    """
    score = state.get("review_score", 0)
    revision_count = state.get("revision_count", 0)

    if score >= PASS_THRESHOLD:
        return "accepted"

    if revision_count >= MAX_REVISIONS:
        return "max_revisions"

    return "revise"
