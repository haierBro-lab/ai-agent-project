"""
Agent 执行接口（Day 15：HITL resume + v2 API type-safe）
========================================================

三个接口：
    POST /api/tasks/{id}/run      启动工作流 → 自动暂停在 approve_gate，返回 RunResult
    GET  /api/tasks/{id}/stream   流式输出 Agent 执行过程（SSE）
    POST /api/tasks/{id}/approve  人工审批（Command(resume=...) 恢复），返回 ApproveResult

Day 15 核心改造：
    1. /run 去掉旧版「astream + ainvoke 两次执行」的浪费，改为单次 ainvoke
    2. 每个 task 挂一个 thread_id = f"task-{task.id}"，checkpointer 按 thread 存 state
    3. /approve 真正调 Command(resume=payload) 恢复工作流，不再是「只改 status」
    4. 【Type-safe】响应模型用 RunResult / ApproveResult 替代 TaskDetail：
       - 显式 NextAction 枚举驱动前端 UI
       - InterruptPayload 结构化暴露 approve_gate 上下文（草稿 + 评分）
       - ainvoke 返回值用 typing.cast 标注为 AgentState，IDE/静态检查可用
    5. /stream 用 astream_events v2 + 检测 interrupt 事件
"""
import json
import time
from typing import cast

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from langgraph.types import Command

from app.database import AsyncSessionLocal, get_db
from app.models import Task, Article, AgentRun, AgentRunStatus, TaskStatus
from app.schemas import (
    RunRequest,
    ApproveRequest,
    TaskDetail,
    RunResult,
    ApproveResult,
    NextAction,
    InterruptPayload,
)
from app.agents.state import AgentState
from app.agents.workflow import get_workflow
from app.agents.memory_service import (
    create_memory_from_feedback,
    sync_platform_memories_to_store,
)
from app.agents.supervisor import PASS_THRESHOLD
from app.core.circuit_breaker import task_semaphore, get_breakers_snapshot
from app.core.errors import CircuitOpen
from app.core import tracing

router = APIRouter(prefix="/api/tasks", tags=["Agent 执行"])


# Day 16：熔断 + 并发监控探针（压测用）
_ops_router = APIRouter(prefix="/api/ops", tags=["运维监控"])


@_ops_router.get("/health")
async def ops_health() -> dict:
    """熔断器 + 信号量实时快照，压测脚本用。"""
    return get_breakers_snapshot()


# ============================================================
# 工具函数
# ============================================================

# * 之后的所有参数都必须作为关键字参数（keyword-only arguments）传递。
# ✅ 正确调用：必须指定参数名
# _thread_config(task_id=123, extra_tags=["prod"])
# ❌ 错误调用：不能按位置传递 extra_tags
# _thread_config(123, ["prod"])  # TypeError!

def _thread_config(task_id: int, *, extra_tags: list[str] | None = None) -> dict:
    """
    LangGraph thread 配置：每个 task 一个 thread，checkpointer 按此键存 state。

    Day 17 扩展：合并 Langfuse CallbackHandler + metadata，实现每个节点一个 span。
    Langfuse 不可用时 `build_callback_config` 返回的 dict 里不含 callbacks，
    LangGraph 调用行为和 Day 16 完全一致（零侵入降级）。
    """
    trace_cfg = tracing.build_callback_config(str(task_id), extra_tags=extra_tags)
    return {
        "configurable": {"thread_id": f"task-{task_id}"},
        **trace_cfg,
    }


def _record_agent_run(
    db: AsyncSession, task_id: int, agent_name: str,
    input_summary: str, output_summary: str, duration_ms: int,
    status: AgentRunStatus = AgentRunStatus.success,
    error_type: str | None = None,
    retry_count: int = 0,
) -> None:
    """记录 Agent 执行日志到 agent_runs 表（Day 16：带可观测性字段）。

    PR-2 说明：这里只用 session.add（同步方法），所以函数保留 def 即可；
    由调用方统一 await db.commit()。
    """
    run = AgentRun(
        task_id=task_id,
        agent_name=agent_name,
        input_summary=input_summary[:500],
        output_summary=output_summary[:500],
        duration_ms=duration_ms,
        status=status,
        error_type=error_type,
        retry_count=retry_count,
    )
    db.add(run)


def _status_str_to_enum(s: str | None) -> AgentRunStatus:
    """节点 execution_meta 里的 status 字符串 → AgentRunStatus 枚举。"""
    if s is None:
        return AgentRunStatus.success
    try:
        return AgentRunStatus(s)
    except ValueError:
        return AgentRunStatus.success


def _flush_execution_meta(db: AsyncSession, task_id: int, state: AgentState) -> None:
    """把 state.execution_meta 里的每条节点执行记录批量落库到 agent_runs。

    为什么不在节点内直接写 DB？
        节点函数是 LangGraph 调度的，不持有 FastAPI 的 db session；
        强行起 SessionLocal() 会和 request 级的事务语义冲突，
        且 checkpointer resume 时节点可能重复执行（埋点会写重复）。
        所以把可观测数据塞进 state 的 execution_meta（reducer 累积），
        由 API 层（持有 request db）统一 flush 入库。
    """
    meta_list = state.get("execution_meta", []) or []
    for meta in meta_list:
        _record_agent_run(
            db=db,
            task_id=task_id,
            agent_name=str(meta.get("agent", "unknown")),
            input_summary=str(meta.get("input_summary", "")),
            output_summary=str(meta.get("output_summary", "")),
            duration_ms=int(meta.get("duration_ms", 0) or 0),
            status=_status_str_to_enum(meta.get("status")),
            error_type=meta.get("error_type"),
            retry_count=int(meta.get("retry_count", 0) or 0),
        )


def _build_initial_state(task: Task) -> AgentState:
    """构建 LangGraph 工作流的初始 State（type-safe：返回 AgentState）。

    构建工作流的初始状态字典，包含所有 Agent 需要的字段
    Day 15：AgentState 改为 total=False，缺省字段合法；此处显式写全有利调试。

    cast 告诉类型检查器（如 mypy、pyright）："相信我，这个值的类型就是指定的类型"。
    它不会在运行时做任何实际的类型转换或验证，纯粹是给静态类型检查器看的。
    """
    return cast(AgentState, {
        "task_id": task.id,
        "topic": task.topic,
        "platform": task.platform,
        "requirements": task.requirements or "无特殊要求",
        "use_web_search": task.use_web_search,
        "use_knowledge_search": task.use_knowledge_search,
        "research_data": "",
        "draft": "",
        "review_score": 0,
        "review_feedback": "",
        "approved": None,
        "human_feedback": "",
        "style_prefs": "",
        "current_agent": "",
        "revision_count": 0,
        "next_stage": "",
        "messages": [],
        "execution_meta": [],
    })


async def _persist_article_from_state(db: AsyncSession, task: Task, state: AgentState) -> None:
    """把工作流 state 的产出字段持久化到 articles 表。

    被 /run、/stream、/approve 三个接口复用，避免代码重复。
    PR-2：改为 async，内部用 select + await 查 Article。
    """
    result = await db.execute(select(Article).where(Article.task_id == task.id))
    article = result.scalar_one_or_none()
    if article is None:
        return
    article.research_data = state.get("research_data", "") or article.research_data
    article.draft = state.get("draft", "") or article.draft
    article.review_score = state.get("review_score") or article.review_score
    article.review_feedback = state.get("review_feedback", "") or article.review_feedback
    article.revision_count = state.get("revision_count", 0)

    # 审批通过 → 同步写入 final_content
    if state.get("approved"):
        article.final_content = state.get("draft", "") or article.draft


async def _snapshot_awaiting(task_id: int) -> bool:
    """读取 thread 快照，判断工作流是否暂停在 approve_gate（interrupt）。"""
    # 这是 LangGraph 的 状态查询 API，会返回一个 StateSnapshot 对象，包含：
    # snapshot.next：下一个要执行的节点名称列表（如 ["approve_gate"]）
    # snapshot.tasks：当前 pending 的任务列表，每个任务可能有 interrupts 属性
    # snapshot.values：当前的 state 字典（所有 Agent 共享的状态）
    workflow = get_workflow()
    snapshot = await workflow.aget_state(_thread_config(task_id))
    # 如果没有下一个节点，说明工作流已结束
    if not snapshot.next:
        return False
    # 检查是否有 interrupt（中断信号）
    # 防御性编程写法：
    # getattr：如果 snapshot 没有 tasks 属性，返回默认值 []
    # or []：如果 getattr 返回 None，再用 [] 兜底
    # 确保后续 for 循环不会报错。
    for t in getattr(snapshot, "tasks", []) or []:
        if t.interrupts:
            return True
    # 兜底检查：即使没有检测到 interrupts，但如果下一个节点是 approve_gate，也认为在等待
    # 这是一个保守策略，防止某些边界情况下漏判
    return "approve_gate" in (snapshot.next or ())


async def _extract_interrupt_payload(task_id: int) -> InterruptPayload | None:
    """从 checkpoint snapshot 提取 approve_gate interrupt 的 payload。

    LangGraph v2 的 Interrupt 对象：
        snapshot.tasks[i].interrupts[j].value 就是 interrupt() 调用时的参数 dict
    即 approve_gate_node 里传入的 {"type": "human_approval", "task_id": ..., "draft": ..., ...}
    """
    workflow = get_workflow()
    snapshot = await workflow.aget_state(_thread_config(task_id))
    for t in getattr(snapshot, "tasks", []) or []:
        for itr in (t.interrupts or ()):
            # 提取 interrupt 的 value（就是 interrupt() 的参数 dict）
            raw = itr.value if isinstance(itr.value, dict) else {}
            # 构造 Pydantic 模型
            try:
                return InterruptPayload(
                    task_id=int(raw.get("task_id", task_id)),
                    topic=str(raw.get("topic", "")),
                    platform=str(raw.get("platform", "")),
                    draft=str(raw.get("draft", "")),
                    review_score=int(raw.get("review_score", 0) or 0),
                    review_feedback=str(raw.get("review_feedback", "") or ""),
                    revision_count=int(raw.get("revision_count", 0) or 0),
                )
            except Exception:
                return None
    return None


async def _determine_next_action(task_id: int, final_state: AgentState) -> NextAction:
    """根据 checkpoint 快照 + state 字段决定下一步动作（type-safe 枚举）。"""
    if await _snapshot_awaiting(task_id):
        return NextAction.needs_human_approval
    if final_state.get("approved") is True:
        return NextAction.approved
    if final_state.get("approved") is False:
        return NextAction.rejected
    return NextAction.running


# ============================================================
# POST /api/tasks/{id}/run  —— 启动工作流
# ============================================================

@router.post("/{task_id}/run", response_model=RunResult)
async def run_workflow(task_id: int, req: RunRequest = None, db: AsyncSession = Depends(get_db)):
    """启动 Agent 工作流（Day 15：单次 ainvoke + interrupt 暂停 + type-safe 响应）。

    PR-2（2026-04-20）：改为 asyncpg 主链路，所有 DB 交互 await。
    """
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.status != TaskStatus.pending:
        raise HTTPException(
            status_code=400,
            detail=f"任务状态为 {task.status.value}，只有 pending 状态可以启动",
        )

    task.status = TaskStatus.researching
    await db.commit()

    initial_state = _build_initial_state(task)
    config = _thread_config(task.id)

    workflow = get_workflow()
    start_time = time.time()
    # Day 16：全局 Semaphore 限流，防止 /run 被外部打爆后把 LLM quota 打穿
    async with task_semaphore:
        try:
            # Day 15 v2：单次 ainvoke，返回值是 state dict，用 cast 标注为 AgentState
            raw_final = await workflow.ainvoke(initial_state, config=config)
            final_state: AgentState = cast(AgentState, raw_final)
        except CircuitOpen as co:
            # 熔断中：task 直接置 failed，记录降级 agent_run 便于排查
            task.status = TaskStatus.failed
            _record_agent_run(
                db, task.id, "workflow",
                input_summary="熔断器 OPEN 拒绝执行",
                output_summary=str(co)[:200],
                duration_ms=int((time.time() - start_time) * 1000),
                status=AgentRunStatus.failed,
                error_type="circuit_open",
                retry_count=0,
            )
            await db.commit()
            raise HTTPException(status_code=503, detail=f"下游服务熔断中：{co}")
        except Exception as e:
            task.status = TaskStatus.pending
            await db.commit()
            raise HTTPException(status_code=500, detail=f"工作流执行失败：{str(e)}")

    total_ms = int((time.time() - start_time) * 1000)

    # ---- 持久化产出 ----
    await _persist_article_from_state(db, task, final_state)

    # ---- Day 16：批量落 agent_runs（状态/错误/重试次数由节点埋点驱动）----
    _flush_execution_meta(db, task.id, final_state)

    # ---- 状态流转 ----
    task.status = TaskStatus.awaiting_approval
    await db.commit()
    await db.refresh(task)

    # ---- Type-safe 响应 ----
    interrupt_payload = await _extract_interrupt_payload(task.id)
    next_action = await _determine_next_action(task.id, final_state)

    return RunResult(
        task=TaskDetail.model_validate(task),
        next_action=next_action,
        interrupt=interrupt_payload,
    )


# ============================================================
# GET /api/tasks/{id}/stream  —— SSE 流式
# ============================================================

@router.get("/{task_id}/stream")
async def stream_workflow(task_id: int, db: AsyncSession = Depends(get_db)):
    """流式输出 Agent 执行过程（Day 15：支持 interrupt 事件推送）。

    SSE 事件类型：
        event: status     Agent 状态变更
        event: token      LLM 生成的文字块
        event: review     审核结果（评分 + 反馈）
        event: interrupt  工作流暂停等待人工审批（Day 15 新增）
        event: done       工作流执行结束（可能是 END 或 interrupt 暂停）
        event: error      执行出错
    """
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    workflow = get_workflow()
    initial_state = _build_initial_state(task)
    config = _thread_config(task.id)

    async def event_stream():
        try:
            task.status = TaskStatus.researching
            await db.commit()

            yield _sse("status", {"agent": "supervisor", "message": f"收到任务：{task.topic}"})

            current_node = ""
            node_labels = {
                "researcher": "Research Agent 调研中...",
                "writer": "Writer Agent 撰写中...",
                "reviewer": "Reviewer Agent 审核中...",
                "approve_gate": "等待人工审批...",
            }

            async for event in workflow.astream_events(initial_state, config=config, version="v2"):
                kind = event["event"]
                name = event.get("name", "")

                if kind == "on_chain_start" and name in node_labels:
                    current_node = name
                    yield _sse("status", {"agent": name, "message": node_labels[name]})

                elif kind == "on_chat_model_stream" and current_node:
                    chunk = event["data"].get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        yield _sse("token", {"agent": current_node, "content": chunk.content})

                elif kind == "on_chain_end" and name in node_labels:
                    if name == "reviewer":
                        output = event.get("data", {}).get("output", {}) or {}
                        score = output.get("review_score", 0)
                        revision = output.get("revision_count", 0)
                        yield _sse("review", {
                            "score": score,
                            "revision_count": revision,
                            "passed": score >= PASS_THRESHOLD,
                            "message": f"审核评分：{score}/10" + (
                                "" if score >= PASS_THRESHOLD
                                else f"，打回修改（第 {revision} 次）"
                            ),
                        })
                    yield _sse("status", {"agent": name, "message": f"{name} 完成"})

            # 工作流结束（END 或 interrupt 暂停）
            snapshot = await workflow.aget_state(config)
            final_state: AgentState = cast(AgentState, snapshot.values or {})

            async with AsyncSessionLocal() as sub_db:
                sub_result = await sub_db.execute(
                    select(Task).where(Task.id == task_id)
                )
                sub_task = sub_result.scalar_one_or_none()
                await _persist_article_from_state(sub_db, sub_task, final_state)
                _flush_execution_meta(sub_db, task_id, final_state)

                if await _snapshot_awaiting(task_id):
                    sub_task.status = TaskStatus.awaiting_approval
                    payload = await _extract_interrupt_payload(task_id)
                    yield _sse("interrupt", payload.model_dump() if payload else {
                        "message": "工作流暂停，等待人工审批",
                    })
                elif final_state.get("approved"):
                    sub_task.status = TaskStatus.approved
                else:
                    sub_task.status = TaskStatus.awaiting_approval
                await sub_db.commit()

            next_action = await _determine_next_action(task_id, final_state)
            yield _sse("done", {
                "message": "工作流执行阶段结束",
                "next_action": next_action.value,
                "review_score": final_state.get("review_score", 0),
                "revision_count": final_state.get("revision_count", 0),
            })

        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _sse(event: str, data: dict) -> str:
    """构造 SSE 格式字符串。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ============================================================
# POST /api/tasks/{id}/approve  —— 人工审批（真正打通 resume + type-safe）
# ============================================================

@router.post("/{task_id}/approve", response_model=ApproveResult)
async def approve_task(task_id: int, req: ApproveRequest, db: AsyncSession = Depends(get_db)):
    """人工审批（Day 15：Command(resume=...) 恢复 + type-safe 响应）。

    PR-2（2026-04-20）：改为 asyncpg 主链路，所有 DB 交互 await。
    """
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.status != TaskStatus.awaiting_approval:
        raise HTTPException(
            status_code=400,
            detail=f"任务状态为 {task.status.value}，只有 awaiting_approval 状态可以审批",
        )

    workflow = get_workflow()
    config = _thread_config(task.id)

    if not await _snapshot_awaiting(task.id):
        raise HTTPException(
            status_code=500,
            detail="工作流未处于可恢复的暂停态，请重新触发 /run",
        )

    resume_payload = {
        "approved": req.approved,
        "feedback": req.feedback or "",
    }

    try:
        if not req.approved and req.save_to_memory and req.feedback:
            await create_memory_from_feedback(
                db,
                platform=task.platform,
                feedback=req.feedback,
                task_id=task.id,
            )
            await sync_platform_memories_to_store(db, task.platform)
        raw_final = await workflow.ainvoke(Command(resume=resume_payload), config=config)
        final_state: AgentState = cast(AgentState, raw_final)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"工作流恢复失败：{str(e)}")

    # ---- 持久化产出 ----
    await _persist_article_from_state(db, task, final_state)

    # ---- Day 16：打回重跑期间产生的新 execution_meta 批量落库 ----
    _flush_execution_meta(db, task.id, final_state)

    # ---- 状态流转 ----
    if req.approved and final_state.get("approved"):
        task.status = TaskStatus.approved
    elif await _snapshot_awaiting(task.id):
        task.status = TaskStatus.awaiting_approval
        _record_agent_run(
            db, task.id, "human_reviewer",
            input_summary=f"人工打回（第 {final_state.get('revision_count', '?')} 轮）",
            output_summary=(req.feedback or "")[:200],
            duration_ms=0,
        )
    else:
        task.status = TaskStatus.rejected if not req.approved else TaskStatus.approved

    await db.commit()
    await db.refresh(task)

    # ---- Type-safe 响应 ----
    interrupt_payload = await _extract_interrupt_payload(task.id)
    next_action = await _determine_next_action(task.id, final_state)

    return ApproveResult(
        task=TaskDetail.model_validate(task),
        next_action=next_action,
        interrupt=interrupt_payload,
    )


@router.post("/{task_id}/approve/stream")
async def stream_approve_task(
    task_id: int,
    req: ApproveRequest,
    db: AsyncSession = Depends(get_db),
):
    """人工审批并流式恢复工作流。

    与 /approve 的业务语义一致，但用 text/event-stream 把 resume 后的节点过程推给前端。
    """
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.status != TaskStatus.awaiting_approval:
        raise HTTPException(
            status_code=400,
            detail=f"任务状态为 {task.status.value}，只有 awaiting_approval 状态可以审批",
        )

    workflow = get_workflow()
    config = _thread_config(task.id)

    if not await _snapshot_awaiting(task.id):
        raise HTTPException(
            status_code=500,
            detail="工作流未处于可恢复的暂停态，请重新触发 /run",
        )

    resume_payload = {
        "approved": req.approved,
        "feedback": req.feedback or "",
    }

    async def event_stream():
        current_node = ""
        node_labels = {
            "writer": "Writer Agent 根据人工反馈重写中...",
            "reviewer": "Reviewer Agent 复审中...",
            "approve_gate": "等待人工审批...",
        }
        try:
            if not req.approved and req.save_to_memory and req.feedback:
                await create_memory_from_feedback(
                    db,
                    platform=task.platform,
                    feedback=req.feedback,
                    task_id=task.id,
                )
                await sync_platform_memories_to_store(db, task.platform)
                yield _sse("status", {
                    "agent": "memory",
                    "message": "人工反馈已保存为长期记忆",
                })

            yield _sse("status", {
                "agent": "approve_gate",
                "message": "已提交人工审批，正在恢复工作流",
            })

            async for event in workflow.astream_events(
                Command(resume=resume_payload),
                config=config,
                version="v2",
            ):
                kind = event["event"]
                name = event.get("name", "")

                if kind == "on_chain_start" and name in node_labels:
                    current_node = name
                    yield _sse("status", {"agent": name, "message": node_labels[name]})

                elif kind == "on_chat_model_stream" and current_node:
                    chunk = event["data"].get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        yield _sse("token", {
                            "agent": current_node,
                            "content": chunk.content,
                        })

                elif kind == "on_chain_end" and name in node_labels:
                    if name == "reviewer":
                        output = event.get("data", {}).get("output", {}) or {}
                        score = output.get("review_score", 0)
                        revision = output.get("revision_count", 0)
                        yield _sse("review", {
                            "score": score,
                            "revision_count": revision,
                            "passed": score >= PASS_THRESHOLD,
                            "message": f"复审评分：{score}/10" + (
                                "" if score >= PASS_THRESHOLD
                                else f"，继续打回修改（第 {revision} 次）"
                            ),
                        })
                    yield _sse("status", {"agent": name, "message": f"{name} 完成"})

            snapshot = await workflow.aget_state(config)
            final_state: AgentState = cast(AgentState, snapshot.values or {})

            await _persist_article_from_state(db, task, final_state)
            _flush_execution_meta(db, task.id, final_state)

            awaiting = await _snapshot_awaiting(task.id)
            if req.approved and final_state.get("approved"):
                task.status = TaskStatus.approved
            elif awaiting:
                task.status = TaskStatus.awaiting_approval
                if not req.approved:
                    _record_agent_run(
                        db, task.id, "human_reviewer",
                        input_summary=f"人工打回（第 {final_state.get('revision_count', '?')} 轮）",
                        output_summary=(req.feedback or "")[:200],
                        duration_ms=0,
                    )
            else:
                task.status = TaskStatus.rejected if not req.approved else TaskStatus.approved

            await db.commit()
            await db.refresh(task)

            if awaiting:
                payload = await _extract_interrupt_payload(task.id)
                yield _sse("interrupt", payload.model_dump() if payload else {
                    "message": "工作流再次暂停，等待人工审批",
                })

            next_action = await _determine_next_action(task.id, final_state)
            yield _sse("done", {
                "message": "审批恢复阶段结束",
                "next_action": next_action.value,
                "review_score": final_state.get("review_score", 0),
                "revision_count": final_state.get("revision_count", 0),
            })
        except Exception as e:
            await db.rollback()
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
