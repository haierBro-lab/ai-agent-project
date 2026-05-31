"""
数据库模型（SQLAlchemy ORM）
=============================

三张表的设计逻辑：
    tasks       用户提交的内容任务（输入）
    articles    Agent 生产的内容产物（输出）
    agent_runs  每个 Agent 的执行记录（可观测性）

关系：
    Task 1:1 Article     一个任务产出一篇文章
    Task 1:N AgentRun    一个任务经历多次 Agent 执行

状态机（TaskStatus）：
    pending → researching → writing → reviewing
        → awaiting_approval → approved / rejected
        → writing（打回修改，循环）

面试要点：
    Q: 为什么 Article 单独一张表，不直接放在 Task 里？
    A: 职责分离 —— Task 是用户输入（不可变），Article 是 Agent 产出（频繁更新）。
       分表后 Task 列表查询不需要 JOIN 大文本字段，性能更好。

    Q: agent_runs 表的作用？
    A: 可观测性 —— 记录每个 Agent 的输入/输出/耗时，
       类似链路追踪（Tracing），用于调试和质量评估。
       Day 17 会接入 Langfuse，这张表是本地备份。
"""
import enum
from datetime import datetime

from sqlalchemy import Boolean, String, Text, Integer, Float, Enum, ForeignKey, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


# ============================================================
# 枚举：任务状态机
# ============================================================

"""
        特性                          说明
    类型安全            IDE 自动补全，静态类型检查
    字符串兼容          可直接与字符串比较、拼接
    数据库友好          SQLAlchemy 自动转换为字符串存储
    可维护性            集中管理所有可能的状态值
    防错性              避免拼写错误导致的 bug

这种 str + enum.Enum 的组合是 Python Web 开发的最佳实践，
在 FastAPI、SQLAlchemy 项目中广泛使用。
它兼顾了类型安全和实用性，是处理固定取值集合（状态、类型、角色等）的理想方案。
"""
class TaskStatus(str, enum.Enum):
    """任务状态 —— 对应 Agent 工作流的各个阶段。"""
    pending = "pending"                       # 待处理
    researching = "researching"               # Research Agent 工作中
    writing = "writing"                       # Writer Agent 工作中
    reviewing = "reviewing"                   # Reviewer Agent 工作中
    awaiting_approval = "awaiting_approval"   # 等待人工审批（HITL）
    approved = "approved"                     # 审批通过
    published = "published"                   # 已发布
    rejected = "rejected"                     # 审批拒绝
    failed = "failed"                         # Day 16：熔断/连续失败导致整体终止


class AgentRunStatus(str, enum.Enum):
    """Agent 执行状态（Day 16 新增：可观测性埋点）。

    区分四类：
        success   节点成功完成
        failed    节点失败（重试用尽 / 直接抛 LLMAuthError 等）
        retried   节点内部发生过重试但最终成功
        degraded  走了降级路径（例如 MCP 挂 → 纯 LLM；LLM 全挂 → 占位文）
    """
    success = "success"
    failed = "failed"
    retried = "retried"
    degraded = "degraded"


class AgentMemoryKind(str, enum.Enum):
    """长期记忆类型。"""
    style_tone = "style_tone"
    avoid = "avoid"
    feedback_rule = "feedback_rule"


class AgentMemorySource(str, enum.Enum):
    """长期记忆来源。"""
    seed = "seed"
    manual = "manual"
    human_feedback = "human_feedback"


# ============================================================
# 表 1：tasks —— 用户提交的内容任务
# ============================================================

class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    topic: Mapped[str] = mapped_column(String(200), comment="内容主题")
    platform: Mapped[str] = mapped_column(String(50), default="wechat", comment="目标平台")
    requirements: Mapped[str | None] = mapped_column(Text, nullable=True, comment="额外要求")
    use_web_search: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", comment="Research Agent 是否联网搜索"
    )
    use_knowledge_search: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", comment="Research Agent 是否检索本地知识库"
    )
    status: Mapped[TaskStatus] = mapped_column(
        Enum(TaskStatus), default=TaskStatus.pending, comment="任务状态"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    # 关系映射
    # PR-2（2026-04-20）：lazy="selectin" 让异步会话下访问关系不触发 MissingGreenlet。
    # MissingGreenlet是 SQLAlchemy 在异步环境中访问关系属性时可能抛出的异常
    #   详情接口本就要全量返回，SELECT IN 合并查询，成本可控。
    """
    SQLAlchemy 的三种加载策略
    
        lazy="select"（默认） - 懒加载
            查询 Task 时不加载 Article
            首次访问 task.article 时，才发起新的 SQL 查询
            问题：在异步环境中，这个"延迟查询"需要 greenlet 支持，否则会报错
            
        lazy="selectin"（推荐用于异步） - 预加载
            查询 Task 时，自动用 SELECT IN 语句预加载关联的 Article
            一次请求，两次查询（但可以合并优化）
            访问 task.article 时不再触发新查询，直接从内存读取
            例如：
                task = await db.get(Task, 1)
                # 执行两条查询：
                # 1. SELECT * FROM tasks WHERE id=1
                # 2. SELECT * FROM articles WHERE task_id IN (1)
                
        lazy="joined" - JOIN 加载
            用 LEFT JOIN 一次性查出 Task + Article
            只有一次查询，但可能产生笛卡尔积
            例如：
                task = await db.get(Task, 1)
                # 执行一条 JOIN 查询：
                # SELECT * FROM tasks LEFT JOIN articles ON tasks.id = articles.task_id WHERE tasks.id=1

    """
    article: Mapped["Article | None"] = relationship(
        back_populates="task", uselist=False, lazy="selectin"
    )
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        back_populates="task", order_by="AgentRun.started_at", lazy="selectin"
    )
    memories: Mapped[list["AgentMemory"]] = relationship(
        back_populates="task", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Task #{self.id} '{self.topic}' [{self.status.value}]>"


# ============================================================
# 表 2：articles —— Agent 产出的内容
# ============================================================

class Article(Base):
    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("tasks.id"), unique=True)

    # Agent 产出物（逐步填充）
    research_data: Mapped[str | None] = mapped_column(Text, nullable=True, comment="调研数据")
    draft: Mapped[str | None] = mapped_column(Text, nullable=True, comment="文章草稿")
    final_content: Mapped[str | None] = mapped_column(Text, nullable=True, comment="最终内容")

    # 审核信息
    review_score: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="审核评分 1-10")
    review_feedback: Mapped[str | None] = mapped_column(Text, nullable=True, comment="审核反馈")
    revision_count: Mapped[int] = mapped_column(Integer, default=0, comment="修改次数")

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    # 关系映射
    task: Mapped["Task"] = relationship(back_populates="article")

    def __repr__(self) -> str:
        return f"<Article task_id={self.task_id} score={self.review_score}>"


# ============================================================
# 表 3：agent_runs —— Agent 执行记录（可观测性）
# ============================================================

class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("tasks.id"))
    agent_name: Mapped[str] = mapped_column(String(50), comment="Agent 名称")
    input_summary: Mapped[str | None] = mapped_column(Text, nullable=True, comment="输入摘要")
    output_summary: Mapped[str | None] = mapped_column(Text, nullable=True, comment="输出摘要")
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="执行耗时(ms)")
    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Day 16 新增：可观测性字段
    status: Mapped[AgentRunStatus] = mapped_column(
        Enum(AgentRunStatus), default=AgentRunStatus.success,
        comment="执行状态：success/failed/retried/degraded",
    )
    error_type: Mapped[str | None] = mapped_column(
        String(50), nullable=True, comment="失败类型（llm_timeout / mcp_unavailable 等）",
    )
    retry_count: Mapped[int] = mapped_column(
        Integer, default=0, comment="重试次数（0 表示首次成功）",
    )

    # Day 17 新增：质量评估字段（Ragas 离线评估回写）
    # 为什么允许 nullable？
    #   Ragas 评估是异步批跑的，Agent 执行时 quality_score 还不存在；
    #   等 scripts/ragas_eval.py 跑完后按 task_id 反查 agent_runs 再 UPDATE。
    # 粒度说明：
    #   一个 task 有多个 agent_runs（researcher/writer/reviewer 各一条），
    #   Day 17 把聚合分数挂到 writer 这行（最能代表「最终产出质量」）。
    quality_score: Mapped[float | None] = mapped_column(
        Float, nullable=True,
        comment="Ragas 质量分数（0~1），仅 writer 行有值",
    )

    # 关系映射
    task: Mapped["Task"] = relationship(back_populates="agent_runs")

    def __repr__(self) -> str:
        return f"<AgentRun {self.agent_name} task_id={self.task_id} {self.status.value} {self.duration_ms}ms>"


class AgentMemory(Base):
    """产品化长期记忆明细表。

    业务数据库是权威来源；LangGraph Store 只保存按平台聚合后的运行时缓存。
    """
    __tablename__ = "agent_memories"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(50), index=True, comment="目标平台")
    kind: Mapped[AgentMemoryKind] = mapped_column(
        Enum(AgentMemoryKind), default=AgentMemoryKind.feedback_rule,
        comment="记忆类型：style_tone/avoid/feedback_rule",
    )
    content: Mapped[str] = mapped_column(Text, comment="记忆内容")
    source: Mapped[AgentMemorySource] = mapped_column(
        Enum(AgentMemorySource), default=AgentMemorySource.manual,
        comment="来源：seed/manual/human_feedback",
    )
    task_id: Mapped[int | None] = mapped_column(ForeignKey("tasks.id"), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    synced_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    task: Mapped["Task | None"] = relationship(back_populates="memories")

    def __repr__(self) -> str:
        return f"<AgentMemory #{self.id} {self.platform}/{self.kind.value} enabled={self.enabled}>"
