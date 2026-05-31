"""
LangGraph 工作流组装（Day 15：记忆系统 + HITL resume）
======================================================

Day 13 版本：线性三步 + reviewer 自动打回循环
Day 15 升级：
    1. 新增 approve_gate 节点：用 interrupt() 暂停，等待 /approve 接口注入决策
    2. compile 时挂 InMemorySaver（短期记忆：checkpoint 快照工作流）
    3. compile 时挂 InMemoryStore（长期记忆：跨任务持久化平台风格偏好）
    4. resume 通过 Command(resume=payload) 注入人工审批结果

图结构（Day 15）：

    START → researcher → writer → reviewer → [review_router]
                           ↑                       │
                           │   "revise"            │ "accepted" / "max_revisions"
                           │                       ↓
                           │                 approve_gate
                           │                  (interrupt 暂停)
                           │                       │ resume
                           │                       ↓
                           │                 [approve_router]
                           │                       │
                           │     "revise_by_human" │
                           └───────────────────────┤
                                                   │
                                          "approved" → END

面试要点：
    Q: 为什么 HITL 要用 interrupt 而不是直接查数据库状态轮询？
    A: interrupt 是 LangGraph 原生的暂停原语 —— workflow 执行到 interrupt 时，
       checkpointer 自动把 State 快照到持久层，进程可以完全退出。
       下次用相同 thread_id + Command(resume=...) 调用，工作流从中断点无缝续跑。
       这比自己维护「任务状态机 + 查表 + 重新拉起 workflow」简洁得多，
       而且是 type-safe 的（resume payload 明确传给 interrupt 返回值）。

    Q: InMemorySaver vs InMemoryStore 的区别？
    A: Saver 存 **单次工作流执行的 checkpoint 链**（thread_id 维度），
       负责「暂停/恢复/时间旅行」；
       Store 存 **跨 thread 的长期记忆**（namespace/key 维度），
       负责「用户偏好、历史学习、跨会话知识」。
       生产环境分别切 PostgresSaver / PostgresStore（或 Redis）。

    Q: 打回重写有上限吗？
    A: 自动打回 MAX_REVISIONS=3 次（reviewer → writer 循环）；
       人工打回不设上限，但每次会把 revision_count +1 传给 writer
       （人工反馈权重高于 reviewer，由 writer prompt 负责融合）。
"""
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from app.agents.state import AgentState
from app.agents.memory import get_checkpointer, get_store
from app.agents.researcher import research_node
from app.agents.writer import writer_node
from app.agents.reviewer import reviewer_node
from app.agents.supervisor import review_router

_workflow = None
_workflow_key: tuple[int, int] | None = None


# ============================================================
# HITL 审批门节点：interrupt 暂停等待人工输入
# ============================================================

def approve_gate_node(state: AgentState) -> dict:
    """人工审批门节点。

    调用 interrupt() 暂停工作流，把当前草稿摆到用户面前等审批。
    /approve 接口通过 Command(resume={"approved": bool, "feedback": str})
    恢复执行，interrupt() 的返回值就是 resume 的 payload。

    interrupt 原理：
        - 第一次走到这里：抛 GraphInterrupt，checkpointer 保存 state，workflow.ainvoke() 返回
        - resume 时：同 thread_id 的 Command(resume=X) 使 interrupt() 返回 X，继续往下执行
    """
    payload = interrupt({
        "type": "human_approval",
        "task_id": state.get("task_id"),
        "topic": state.get("topic"),
        "platform": state.get("platform"),
        "draft": state.get("draft", ""),
        "review_score": state.get("review_score", 0),
        "review_feedback": state.get("review_feedback", ""),
        "revision_count": state.get("revision_count", 0),
    })

    # payload 形如 {"approved": True/False, "feedback": "..."}
    # isinstance(payload, dict)，检查 payload 是否是字典类型，这是为了兼容不同的调用方式
    # 如果是字典：payload.get("approved", False)，从字典中获取 "approved" 键的值，如果键不存在，默认值为 False，外层再用 bool() 转换为布尔类型（确保类型安全）
    # 如果不是字典：bool(payload)，直接将整个 payload 转换为布尔值，例如：payload=True → approved=True
    approved = bool(payload.get("approved", False)) if isinstance(payload, dict) else bool(payload)
    human_feedback = payload.get("feedback", "") if isinstance(payload, dict) else ""

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "current_agent": "approve_gate",
        "next_stage": "approved" if approved else "revise",
    }


def approve_router(state: AgentState) -> str:
    """approve_gate 之后的条件路由。

    人工通过 → END
    人工打回 → 回到 writer（带 human_feedback 重写）
    """
    return "approved" if state.get("approved") else "revise_by_human"


# ============================================================
# 图装配
# ============================================================

def build_workflow(checkpointer, store):
    """构建 Day 15 版工作流。

    关键变化相对 Day 13：
        - 新增 approve_gate 节点（interrupt 暂停）
        - reviewer 条件边的 accepted / max_revisions 都指向 approve_gate（人工兜底）
        - approve_gate 条件边：approved → END，revise_by_human → writer
        - compile 时传 checkpointer + store（短期 + 长期记忆）

    Returns:
        compiled CompiledStateGraph，支持 ainvoke/astream + resume 恢复
    """
    graph = StateGraph(AgentState)

    # --- 节点 ---
    graph.add_node("researcher", research_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("approve_gate", approve_gate_node)

    # --- 确定性边 ---
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "reviewer")

    # --- reviewer 条件边 ---
    # Day 15：无论 accepted 还是 max_revisions 都走 approve_gate，
    #        让人工做最终决策（max_revisions 说明自动反馈收敛不了，
    #        更需要人工介入，不能直接 END）
    graph.add_conditional_edges(
        source="reviewer",
        path=review_router,
        path_map={
            "accepted": "approve_gate",
            "revise": "writer",
            "max_revisions": "approve_gate",
        },
    )

    # --- approve_gate 条件边 ---
    graph.add_conditional_edges(
        source="approve_gate",
        path=approve_router,
        path_map={
            "approved": END,
            "revise_by_human": "writer",
        },
    )

    # --- 编译：挂短期 + 长期记忆 ---
    return graph.compile(checkpointer=checkpointer, store=store)


def get_workflow():
    """返回绑定当前持久化后端的编译图实例。"""
    global _workflow, _workflow_key

    current_checkpointer = get_checkpointer()
    current_store = get_store()
    current_key = (id(current_checkpointer), id(current_store))

    if _workflow is None or _workflow_key != current_key:
        _workflow = build_workflow(current_checkpointer, current_store)
        _workflow_key = current_key

    return _workflow
