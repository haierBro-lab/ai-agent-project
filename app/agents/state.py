"""
LangGraph 工作流状态定义
========================

State 是 LangGraph 的核心 —— 所有 Agent 节点共享同一个 State，
每个节点读取 State、执行操作、返回更新后的字段。

Day 15 新增字段（HITL + 长期记忆）：
    - approved：人工审批结果（True/False/None），由 /approve 接口通过 Command(resume=...) 注入
    - human_feedback：人工反馈（优先级高于 reviewer 自动反馈）
    - style_prefs：从长期 Store 读取的平台风格偏好（跨任务复用）

设计思路：
    - task_id / topic / platform / requirements：从数据库 Task 传入，只读
    - research_data：Research Agent 写入
    - draft：Writer Agent 写入
    - review_score / review_feedback：Reviewer Agent 写入（Day 13）
    - approved / human_feedback：人工审批 interrupt 后注入（Day 15）
    - style_prefs：Store 读取的长期记忆（Day 15）
    - messages：LangGraph 消息列表，用于 Agent 之间传递上下文
    - current_agent：当前正在执行的 Agent 名称（用于 SSE 推送状态）
"""
import operator
from typing import TypedDict, Annotated, Literal, Optional

from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    """工作流共享状态。

    使用 total=False：允许字段缺省，符合 LangGraph State 渐进填充的语义。
    （避免 HITL resume 时因为字段未初始化导致 TypedDict 校验失败）

    每个字段的归属：
        - 输入层（API 写入）：task_id, topic, platform, requirements
        - 检索开关（API 写入）：use_web_search, use_knowledge_search
        - Research Agent 写入：research_data
        - Writer Agent 写入：draft
        - Reviewer Agent 写入（Day 13）：review_score, review_feedback
        - HITL 注入（Day 15）：approved, human_feedback
        - 长期 Store 注入（Day 15）：style_prefs
        - 流程控制：current_agent, revision_count
        - LangGraph 内置：messages（使用 add_messages reducer 自动追加）
    """
    # ---- 任务输入（从数据库 Task 传入） ----
    task_id: int
    topic: str
    platform: str
    requirements: str
    use_web_search: bool
    use_knowledge_search: bool

    # ---- Agent 产出物 ----
    research_data: str       # Research Agent 的调研报告
    draft: str               # Writer Agent 的文章草稿

    # ---- Reviewer Agent（Day 13 填充） ----
    review_score: int        # 审核评分 1-10
    review_feedback: str     # 审核反馈

    # ---- HITL 人工审批（Day 15 填充） ----
    approved: Optional[bool]         # None=未审批，True=通过，False=打回
    human_feedback: str              # 人工审批反馈（优先级高于 review_feedback）

    # ---- 长期记忆（Day 15 从 Store 读取） ----
    style_prefs: str                 # 平台风格偏好文本（跨任务复用）

    # ---- 流程控制 ----
    current_agent: str                                 # 当前执行的 Agent 名称
    revision_count: int                                # 修改次数（打回重写时 +1）
    next_stage: Literal["approved", "revise", ""]      # approve_gate 的决策结果

    # ---- LangGraph 消息列表 ----
    # add_messages reducer：每次返回的 messages 自动追加，不会覆盖
    messages: Annotated[list[BaseMessage], add_messages]

    # ---- Day 16 可观测性埋点 ----
    # 每个节点执行后追加一个 dict：
    #     {"agent": str, "status": str, "error_type": str|None,
    #      "retry_count": int, "duration_ms": int, "degraded": bool}
    # 用 operator.add reducer 自动累积（不会覆盖之前的记录），
    # /run 接口把这个列表批量写入 agent_runs 表。
    execution_meta: Annotated[list[dict], operator.add]
