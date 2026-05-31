"""
Reviewer Agent —— 内容质量审核
===============================

职责：
    审核 Writer Agent 生成的文章草稿，输出结构化评分和反馈。
    评分 1-10 分，低于 7 分会被打回给 Writer 修改。

设计：
    - 使用 JSON 结构化输出，确保评分可解析
    - temperature=0.2：审核偏客观，低温度保证一致性
    - 输入：AgentState 中的 draft / topic / platform / requirements
    - 输出：更新 review_score / review_feedback / revision_count / current_agent / messages

评分标准：
    9-10  优秀，可直接发布
    7-8   良好，小瑕疵但可接受
    5-6   一般，需要修改后重新审核
    1-4   较差，需要大幅修改
"""
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import time

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.agents.state import AgentState
from app.core.errors import LLMError, LLMInvalidResponse
from app.core.retry import RetryStats, run_with_llm_retry


# ---- LLM 实例（Reviewer Agent 专用） ----
reviewer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,          # 审核偏客观，低温度保证评分一致性
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

# ---- System Prompt ----
REVIEWER_SYSTEM_PROMPT = """你是一个严格的内容质量审核专家。

你的任务是审核一篇文章草稿，从多个维度评分并给出具体反馈。

## 评分维度（每项 1-10 分）

1. **内容质量**：信息准确性、深度、原创性
2. **结构组织**：逻辑清晰、段落衔接、层次分明
3. **平台适配**：是否符合目标平台的风格和字数要求
4. **可读性**：语言流畅、易于理解、无错别字
5. **吸引力**：标题、开头是否抓人，能否引发互动

## 输出格式（必须严格遵循 JSON）

```json
{
    "scores": {
        "content_quality": 8,
        "structure": 7,
        "platform_fit": 9,
        "readability": 8,
        "engagement": 6
    },
    "overall_score": 7,
    "summary": "一句话总结审核结论",
    "strengths": ["优点1", "优点2"],
    "improvements": ["需要改进的具体点1", "需要改进的具体点2"],
    "revision_suggestions": "如果需要修改，给出具体修改建议"
}
```

## 评分标准
- overall_score 是五个维度的综合评分（不是简单平均，根据文章类型加权）
- 9-10：优秀，可直接发布
- 7-8：良好，小瑕疵但可接受
- 5-6：一般，需要修改
- 1-4：较差，需要大幅修改

## 注意事项
- 必须输出合法的 JSON，不要添加额外文字
- 评分要客观公正，不要所有文章都给高分
- improvements 和 revision_suggestions 要具体可操作，不要泛泛而谈
"""


def _parse_review_response(content: str) -> dict:
    """解析 Reviewer LLM 的 JSON 响应。

    处理 LLM 输出中可能包含的 markdown 代码块标记。
    如果 JSON 解析失败，返回默认的低分结果，迫使重新审核。

    Args:
        content: LLM 原始输出字符串

    Returns:
        解析后的 dict，包含 overall_score / summary / improvements 等字段
    """
    # 清理 markdown 代码块标记（LLM 有时会加 ```json ... ```）
    cleaned = content.strip()
    if cleaned.startswith("```"):
        # 去掉首行 ```json 和末尾 ```
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # JSON 解析失败，返回保守的低分结果
        return {
            "scores": {},
            "overall_score": 5,
            "summary": "审核响应解析失败，建议重新审核",
            "strengths": [],
            "improvements": ["LLM 输出格式异常，无法解析评分"],
            "revision_suggestions": "请检查文章质量并重新生成",
        }


async def reviewer_node(state: AgentState) -> dict:
    """Reviewer Agent 节点函数。

    审核 Writer 的文章草稿，输出结构化评分和反馈。
    每次审核会递增 revision_count（用于打回重写计数）。

    Args:
        state: 当前工作流状态，包含 draft / topic / platform 等

    Returns:
        更新 review_score / review_feedback / revision_count / current_agent / messages
    """
    draft = state["draft"]
    topic = state["topic"]
    platform = state["platform"]
    requirements = state.get("requirements", "无特殊要求")
    revision_count = state.get("revision_count", 0)

    # 构建用户消息
    user_prompt = f"""请审核以下文章草稿：

**主题**：{topic}
**目标平台**：{platform}
**额外要求**：{requirements}
**当前修改轮次**：第 {revision_count + 1} 轮

## 文章草稿
{draft}

请严格按照 JSON 格式输出审核结果。"""

    # 调用 LLM（带重试 + 埋点）
    messages = [
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]
    stats = RetryStats()
    start_ts = time.time()
    try:
        response = await run_with_llm_retry(
            lambda: reviewer_llm.ainvoke(messages),
            stats=stats,
            max_attempts=3,
            base_wait=1.0,
            max_wait=15.0,
        )
        raw_content = response.content if hasattr(response, "content") else str(response)
    except LLMError as llm_exc:
        # 降级：审核 LLM 不可用 —— 返回中性评分 6 分 + 降级反馈
        # 6 分会触发自动打回（PASS_THRESHOLD=7），writer 重试可能恢复
        print(f"[reviewer_node] LLM 调用失败（{llm_exc.error_type}），走降级评分：{llm_exc}")
        fallback_result = {
            "scores": {},
            "overall_score": 6,
            "summary": f"审核模型暂时不可用（{llm_exc.error_type}），给出保守评分",
            "strengths": [],
            "improvements": ["审核链路异常，建议人工复核"],
            "revision_suggestions": "等待模型恢复后重新触发审核",
        }
        feedback_text = json.dumps(fallback_result, ensure_ascii=False, indent=2)
        duration_ms = int((time.time() - start_ts) * 1000)
        return {
            "review_score": 6,
            "review_feedback": feedback_text,
            "revision_count": revision_count + 1,
            "current_agent": "reviewer",
            "messages": [HumanMessage(content="[reviewer] LLM 降级评分 6")],
            "execution_meta": [{
                "agent": "reviewer",
                "status": "degraded",
                "error_type": llm_exc.error_type,
                "retry_count": stats.retry_count,
                "duration_ms": duration_ms,
                "degraded": True,
                "input_summary": f"审核文章（第 {revision_count + 1} 轮）"[:500],
                "output_summary": "LLM 降级，评分 6"[:200],
            }],
        }

    # 解析结构化输出
    review_result = _parse_review_response(raw_content)
    overall_score = review_result.get("overall_score", 5)
    # 将完整审核结果序列化为反馈字符串（供 Writer 打回时参考）
    feedback_text = json.dumps(review_result, ensure_ascii=False, indent=2)

    duration_ms = int((time.time() - start_ts) * 1000)
    status = "retried" if stats.retry_count > 0 else "success"

    return {
        "review_score": overall_score,
        "review_feedback": feedback_text,
        "revision_count": revision_count + 1,
        "current_agent": "reviewer",
        "messages": [HumanMessage(content=f"[reviewer] 评分 {overall_score}/10 status={status}")],
        "execution_meta": [{
            "agent": "reviewer",
            "status": status,
            "error_type": None,
            "retry_count": stats.retry_count,
            "duration_ms": duration_ms,
            "degraded": False,
            "input_summary": f"审核文章（第 {revision_count + 1} 轮），评分 {overall_score}"[:500],
            "output_summary": feedback_text[:200],
        }],
    }
