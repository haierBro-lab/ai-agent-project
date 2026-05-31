"""
Writer Agent —— 内容创作（Day 15：接长期记忆 + 处理人工反馈）
===============================================================

职责：
    接收 Research Agent 的调研报告，结合平台特性，生成一篇完整的内容文章。

设计：
    - 根据 platform 字段切换写作风格（PLATFORM_STYLES 静态兜底）
    - Day 15 新增：从 Store 读取「长期记忆」—— 跨任务沉淀的平台风格偏好
    - 输入：AgentState 中的 research_data / topic / platform / requirements
    - 输出：更新 AgentState 的 draft + messages + current_agent

    两种打回场景的融合（Day 15）：
        1. Reviewer 自动打回（revision_count > 0，review_feedback 非空）
        2. 人工 HITL 打回（human_feedback 非空）
        人工反馈优先级更高：若两者同时存在，以 human_feedback 为主。
"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import time

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.agents.state import AgentState
from app.agents.memory import load_style_prefs_text
from app.core.errors import LLMError
from app.core.retry import RetryStats, run_with_llm_retry


# ---- LLM 实例（Writer Agent 专用） ----
writer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,          # 创作类任务，适当提高温度增加创意
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

# ---- 不同平台的写作风格指导（静态兜底，Day 15 由 Store 的风格偏好补充） ----
PLATFORM_STYLES: dict[str, str] = {
    "wechat": """微信公众号风格：
- 标题吸引眼球，善用数字和疑问句
- 开头 3 句话必须抓住读者（痛点/故事/数据）
- 段落短小精悍，每段不超过 3-4 行
- 适当使用 emoji 分隔段落
- 结尾引导互动（点赞/在看/转发）
- 字数：1500-3000 字""",

    "xiaohongshu": """小红书风格：
- 标题用 emoji + 关键词，如「🔥 亲测有效！...」
- 第一句话就要给结论或吸引点
- 分点列出，善用 ✅❌💡 等符号
- 口语化、亲切感、像朋友分享
- 结尾加话题标签 #xxx#
- 字数：500-1000 字""",

    "zhihu": """知乎风格：
- 专业、有深度、逻辑严密
- 先亮观点，再展开论证
- 善用引用、数据、案例支撑
- 分层次、有小标题
- 字数：2000-5000 字""",

    "weibo": """微博风格：
- 简短有力，一条微博 140 字以内
- 善用话题 #话题# 和 @提及
- 口语化、有态度、能引发讨论
- 可以分多条连发
- 字数：100-300 字""",
}

# ---- System Prompt ----
WRITER_SYSTEM_PROMPT = """你是一个专业的内容创作者，擅长根据调研资料撰写高质量文章。

## 你的工作流程

1. 仔细阅读调研报告，提取核心信息
2. 根据目标平台的风格要求组织内容
3. 确保文章有清晰的结构：标题 → 开头 → 正文 → 结尾
4. 输出完整的、可直接发布的文章

## 写作原则
- 信息准确：基于调研报告的事实，不自行编造数据
- 风格匹配：严格遵循目标平台的写作风格
- 结构清晰：有明确的段落划分和逻辑递进
- 读者友好：语言流畅，避免堆砌术语

## 反馈优先级（Day 15）
- 若收到【人工审批反馈】，优先级最高，必须逐条落实
- 若收到【自动审核反馈】，次优先级
- 两者都有时：以人工反馈为主线，自动反馈作为补充参考
"""


async def writer_node(state: AgentState) -> dict:
    """Writer Agent 节点函数。

    Day 15 改动：
        - 读取 Store 中的长期风格偏好，拼到 prompt
        - 区分 human_feedback（人工打回）与 review_feedback（自动打回）两条反馈路径
        - 人工反馈优先级高于自动反馈

    Args:
        state: 当前工作流状态

    Returns:
        更新 draft / current_agent / messages / style_prefs
    """
    topic = state["topic"]
    platform = state["platform"]
    requirements = state.get("requirements", "无特殊要求")
    research_data = state["research_data"]
    revision_count = state.get("revision_count", 0)
    review_feedback = state.get("review_feedback", "")
    human_feedback = state.get("human_feedback", "")

    # 静态兜底 + 长期记忆补强
    style_guide = PLATFORM_STYLES.get(platform, PLATFORM_STYLES["wechat"])
    style_prefs_text = await load_style_prefs_text(platform)

    user_prompt = f"""请根据以下调研报告，撰写一篇适合 {platform} 平台的文章。

**主题**：{topic}
**额外要求**：{requirements}

## 平台风格要求
{style_guide}
"""

    if style_prefs_text:
        user_prompt += f"\n## 跨任务沉淀的偏好\n{style_prefs_text}\n"

    user_prompt += f"\n## 调研报告\n{research_data}"

    # 人工打回：最高优先级反馈
    if human_feedback:
        user_prompt += f"""

## ⚠️ 人工审批反馈（最高优先级，必须落实）
{human_feedback}

旧稿参考：
{state.get('draft', '')}
"""

    # 自动打回：次优先级反馈
    elif revision_count > 0 and review_feedback:
        user_prompt += f"""

## ⚠️ 自动审核反馈（第 {revision_count} 次修改）
请根据以下反馈修改文章：
{review_feedback}

旧稿参考：
{state.get('draft', '')}
"""

    # 调用 LLM（带重试 + 埋点）
    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]
    stats = RetryStats()
    start_ts = time.time()
    degraded = False
    try:
        response = await run_with_llm_retry(
            lambda: writer_llm.ainvoke(messages),
            stats=stats,
            max_attempts=3,
            base_wait=1.0,
            max_wait=15.0,
        )
        draft_text = response.content if hasattr(response, "content") else str(response)
        status = "retried" if stats.retry_count > 0 else "success"
        error_type = None
    except LLMError as llm_exc:
        # 降级：所有重试都失败 —— 返回占位草稿，让 reviewer 打低分触发人工审批
        print(f"[writer_node] LLM 调用失败（{llm_exc.error_type}），走降级：{llm_exc}")
        draft_text = (
            f"[LLM 调用失败降级稿] 主题：{topic} / 平台：{platform}\n\n"
            f"由于模型服务暂时不可用（{llm_exc.error_type}），已自动生成占位草稿。"
            f"请人工介入手动改写或重新触发 /run。"
        )
        degraded = True
        status = "degraded"
        error_type = llm_exc.error_type

    duration_ms = int((time.time() - start_ts) * 1000)
    meta_entry = {
        "agent": "writer",
        "status": status,
        "error_type": error_type,
        "retry_count": stats.retry_count,
        "duration_ms": duration_ms,
        "degraded": degraded,
        "input_summary": f"撰写 {platform} 文章（第 {revision_count + 1} 轮）"[:500],
        "output_summary": draft_text[:200],
    }

    return {
        "draft": draft_text,
        "current_agent": "writer",
        "style_prefs": style_prefs_text,
        # 写完清掉 human_feedback，避免下一轮 reviewer 误以为还有未落实的人工反馈
        "human_feedback": "",
        "messages": [HumanMessage(content=f"[writer] 草稿长度 {len(draft_text)} status={status}")],
        "execution_meta": [meta_entry],
    }
