"""
API 请求/响应模型（Pydantic v2）
=================================

设计原则：
    - 请求模型（XxxCreate）：只包含用户需要填的字段
    - 响应模型（XxxResponse）：包含所有需要返回的字段
    - 详情模型（XxxDetail）：嵌套关联数据

    对标 Java：类似 DTO（Data Transfer Object），
    但 Pydantic 同时做数据验证 + 序列化 + 文档生成。

model_config = {"from_attributes": True} 的作用：
    允许从 SQLAlchemy ORM 对象直接转换为 Pydantic 模型。
    对标 Java 的 BeanUtils.copyProperties() 或 MapStruct。
"""
from datetime import datetime

from pydantic import BaseModel, Field


# ============================================================
# Task 相关
# ============================================================

class TaskCreate(BaseModel):
    """创建任务请求。"""
    topic: str = Field(..., min_length=1, max_length=200, description="内容主题")
    platform: str = Field(default="wechat", description="目标平台：wechat/xiaohongshu/zhihu/weibo")
    requirements: str | None = Field(default=None, description="额外要求（风格、字数、关键词等）")
    use_web_search: bool = Field(default=True, description="是否启用联网搜索")
    use_knowledge_search: bool = Field(default=True, description="是否启用本地知识库检索")


class TaskResponse(BaseModel):
    """任务列表响应（不含关联数据，轻量）。"""
    id: int
    topic: str
    platform: str
    requirements: str | None
    use_web_search: bool
    use_knowledge_search: bool
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class TaskDetail(TaskResponse):
    """任务详情响应（含文章 + Agent 执行记录）。"""
    article: "ArticleResponse | None" = None
    agent_runs: list["AgentRunResponse"] = []


# ============================================================
# Article 相关
# ============================================================

class ArticleResponse(BaseModel):
    """文章产出响应。"""
    id: int
    research_data: str | None
    draft: str | None
    final_content: str | None
    review_score: int | None
    review_feedback: str | None
    revision_count: int

    model_config = {"from_attributes": True}


# ============================================================
# AgentRun 相关
# ============================================================

class AgentRunResponse(BaseModel):
    """Agent 执行记录响应。"""
    id: int
    agent_name: str
    input_summary: str | None
    output_summary: str | None
    duration_ms: int | None
    started_at: datetime

    model_config = {"from_attributes": True}


# ============================================================
# Agent 执行相关
# ============================================================

class RunRequest(BaseModel):
    """启动 Agent 工作流的请求（Day 12 扩展更多参数）。"""
    pass


class ApproveRequest(BaseModel):
    """人工审批请求。"""
    approved: bool = Field(..., description="是否通过审批")
    feedback: str | None = Field(default=None, description="审批意见")
    save_to_memory: bool = Field(
        default=False,
        description="打回时是否将人工反馈沉淀为该平台长期记忆",
    )


class AgentMemoryCreate(BaseModel):
    """创建长期记忆。"""
    platform: str = Field(..., min_length=1, max_length=50)
    kind: str = Field(default="feedback_rule", description="style_tone/avoid/feedback_rule")
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual", description="seed/manual/human_feedback")
    task_id: int | None = None
    enabled: bool = True


class AgentMemoryUpdate(BaseModel):
    """更新长期记忆。"""
    platform: str | None = Field(default=None, min_length=1, max_length=50)
    kind: str | None = None
    content: str | None = Field(default=None, min_length=1)
    enabled: bool | None = None


class AgentMemoryResponse(BaseModel):
    """长期记忆响应。"""
    id: int
    platform: str
    kind: str
    content: str
    source: str
    task_id: int | None
    enabled: bool
    synced_at: datetime | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ============================================================
# Day 15：Type-safe HITL 响应模型
# ============================================================
#
# 旧版（Day 13）/run、/approve 只返回 TaskDetail，前端需要猜测
# 「下一步能做什么」。Day 15 的 v2 API 改造：
#   - NextAction 用枚举把「下一步动作」显式写入响应
#   - InterruptPayload 结构化暴露 approve_gate 的上下文（draft + score）
#   - RunResult / ApproveResult 包装 TaskDetail + 上面两项，类型完备
# 好处：前端可按 next_action 精确驱动 UI，不再靠查 status 字段拼逻辑。
# ============================================================

import enum


class NextAction(str, enum.Enum):
    """工作流的下一步可执行动作（type-safe 驱动前端 UI）。"""
    needs_human_approval = "needs_human_approval"   # 停在 approve_gate，前端显示审批面板
    approved = "approved"                            # 走到 END 且通过，可发布
    rejected = "rejected"                            # 走到 END 但被拒绝（兜底极端场景）
    running = "running"                              # 仍在运行中（理论上 ainvoke 返回时不应出现）


class InterruptPayload(BaseModel):
    """approve_gate 暂停时的结构化上下文 —— 喂给前端审批 UI。"""
    task_id: int = Field(..., description="任务 ID")
    topic: str = Field(..., description="主题")
    platform: str = Field(..., description="目标平台")
    draft: str = Field(..., description="待审批草稿全文")
    review_score: int = Field(..., ge=0, le=10, description="Reviewer 自动评分")
    review_feedback: str = Field(default="", description="Reviewer 自动反馈（JSON 字符串）")
    revision_count: int = Field(..., ge=0, description="已修改轮次")


class RunResult(BaseModel):
    """POST /api/tasks/{id}/run 的 type-safe 响应。

    替代 Day 13 的 TaskDetail 单返回，显式告诉前端：
      - task：常规任务详情
      - next_action：下一步能做什么（枚举）
      - interrupt：如果暂停在 approve_gate，这里带草稿详情
    """
    task: TaskDetail
    next_action: NextAction = Field(..., description="前端该展示哪种 UI")
    interrupt: InterruptPayload | None = Field(default=None, description="暂停态下的审批上下文")


class ApproveResult(BaseModel):
    """POST /api/tasks/{id}/approve 的 type-safe 响应。

    人工打回时工作流会 writer → reviewer → approve_gate 再次暂停，
    此时 next_action 仍是 needs_human_approval + interrupt 非空；
    通过则 next_action=approved，interrupt 为 None。
    """
    task: TaskDetail
    next_action: NextAction
    interrupt: InterruptPayload | None = Field(default=None)


# ============================================================
# Day 19：评估面板 + 成本看板响应模型
# ============================================================
#
# 底层逻辑：
#   - /api/analytics/eval 是 Ragas 评估的"对外面"——把 data/ragas_report.json
#     + agent_runs.quality_score 融合成前端好画的结构
#   - /api/analytics/cost 用 agent_runs 现有埋点（status/duration_ms/retry_count）
#     做"运行成本看板"：不依赖 Token 字段，Token 引 Langfuse UI
#   - 两个端点都是只读聚合，冻结期 safe（不改 Day 17 已冻结的业务契约）
# ============================================================


class EvalMetricStats(BaseModel):
    """Ragas 单指标聚合（对齐 ragas_eval.summarize 的产出结构）。"""
    mean: float | None = Field(default=None, description="平均分（0~1）")
    min: float | None = Field(default=None)
    max: float | None = Field(default=None)
    valid_count: int = Field(default=0, description="参与平均的样本数")
    nan_count: int = Field(default=0, description="NaN 样本数")
    valid_rate: float = Field(default=0.0, description="有效样本率 0~1")


class EvalSampleRow(BaseModel):
    """单样本评估结果（用于"质量漂移"逐条展示）。"""
    task_id: int | None = None
    faithfulness: float | None = None
    response_relevancy: float | None = None
    llm_context_precision_with_reference: float | None = None


class AgentQualitySlice(BaseModel):
    """按 agent_name 聚合的 quality_score 快照（只看 writer 行）。"""
    task_id: int
    agent_name: str
    quality_score: float | None
    started_at: datetime


class EvalSummary(BaseModel):
    """评估面板响应 —— 由 /api/analytics/eval 返回。"""
    report_exists: bool = Field(..., description="ragas_report.json 是否存在")
    dataset_size: int = Field(default=0, description="评估样本数")
    aggregates: dict[str, EvalMetricStats] = Field(
        default_factory=dict, description="按指标聚合：faithfulness / response_relevancy / ..."
    )
    rows: list[EvalSampleRow] = Field(default_factory=list)
    recent_quality_scores: list[AgentQualitySlice] = Field(
        default_factory=list, description="最近回写到 agent_runs 的质量分（时间倒序）"
    )
    langfuse_host: str | None = Field(
        default=None, description="Langfuse UI 地址（启用时）"
    )


class AgentCostBreakdown(BaseModel):
    """按 Agent 维度聚合的运行成本快照。"""
    agent_name: str
    total_runs: int = Field(..., description="总调用次数")
    success_runs: int
    failed_runs: int
    degraded_runs: int
    retried_runs: int
    avg_duration_ms: float | None = None
    p95_duration_ms: float | None = None
    total_duration_ms: int = 0


class StatusBreakdown(BaseModel):
    """任务状态分布（看平台整体健康度）。"""
    status: str
    count: int


class CostSummary(BaseModel):
    """成本/运行看板响应 —— 由 /api/analytics/cost 返回。

    注意：Token 用量不在本响应里，因为 agent_runs 没埋点。
    前端用 `langfuse_host` 字段跳转到外部 UI 查看 Token 成本明细。
    """
    total_tasks: int
    total_agent_runs: int
    overall_success_rate: float = Field(..., ge=0.0, le=1.0)
    avg_task_duration_ms: float | None = None
    agents: list[AgentCostBreakdown] = Field(default_factory=list)
    status_breakdown: list[StatusBreakdown] = Field(default_factory=list)
    langfuse_host: str | None = Field(
        default=None, description="Token/成本去 Langfuse UI 看；未启用时为 null"
    )
