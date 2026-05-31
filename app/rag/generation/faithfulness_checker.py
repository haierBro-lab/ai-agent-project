"""
Faithfulness Checker（Day 30）
================================

检测 RAG 生成答案是否「忠实于」检索到的上下文——即幻觉检测。

两种后端：
    1. LLM-as-Judge（默认）：把 context + answer 发给 LLM，让它判断哪些句子有来源支持
    2. NLI（可选扩展）：用 sentence-transformers NLI 模型打分（本项目暂不实现，留接口）

输出：
    FaithfulnessResult
        score          : 0.0~1.0（有来源支持的句子比例）
        supported      : 被支持的句子列表
        unsupported    : 可能是幻觉的句子列表
        is_faithful    : score >= threshold（默认 0.5）

参考：
    Ragas faithfulness metric 思路（但这里是 prompt-based 近似，不依赖 ragas 库）
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_FAITHFULNESS_PROMPT = """\
以下是参考文献（context）和基于参考文献生成的答案（answer）。
请逐句判断答案中每个陈述是否有 context 支持。

判断标准：
- SUPPORTED：context 中有明确文字或可合理推断出此陈述
- UNSUPPORTED：context 中没有依据，可能是幻觉或模型自己添加的知识

输出格式（JSON 数组，每个元素对应答案中一个主要陈述）：
[
  {{"sentence": "陈述原文", "verdict": "SUPPORTED"}},
  {{"sentence": "陈述原文", "verdict": "UNSUPPORTED"}}
]

Context:
{context}

Answer:
{answer}"""


@dataclass
class FaithfulnessResult:
    """幻觉检测结果。"""

    score: float                          # 支持率（0.0~1.0）
    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    is_faithful: bool = True              # score >= threshold

    @property
    def hallucination_rate(self) -> float:
        """幻觉比例 = 1 - faithfulness score。"""
        return 1.0 - self.score


class FaithfulnessChecker:
    """幻觉检测器：LLM-as-Judge 模式。"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        threshold: float = 0.5,
    ) -> None:
        """
        Args:
            model     : 用于评判的 LLM
            threshold : score >= threshold 视为 faithful
        """
        self._model = model
        self.threshold = threshold
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    def _parse_verdicts(self, raw_json: str) -> tuple[list[str], list[str]]:
        """解析 LLM 返回的 JSON，提取 SUPPORTED / UNSUPPORTED 句子。"""
        import json

        # 提取 JSON 数组（兼容 LLM 在 json 前后可能带的文字）
        match = re.search(r"\[.*\]", raw_json, re.DOTALL)
        if not match:
            logger.warning("[faithfulness] 无法解析 JSON，返回空结果")
            return [], []

        try:
            items = json.loads(match.group())
        except json.JSONDecodeError as exc:
            logger.warning("[faithfulness] JSON 解析失败: %s", exc)
            return [], []

        supported: list[str] = []
        unsupported: list[str] = []
        for item in items:
            sentence = item.get("sentence", "")
            verdict = item.get("verdict", "").upper()
            if verdict == "SUPPORTED":
                supported.append(sentence)
            else:
                unsupported.append(sentence)
        return supported, unsupported

    async def check(
        self,
        answer: str,
        context: str,
    ) -> FaithfulnessResult:
        """
        检测 answer 对 context 的忠实度。

        Args:
            answer  : RAG 生成的答案文本
            context : 供参考的上下文（ContextCompressor 压缩后的文本）

        Returns:
            FaithfulnessResult
        """
        if not answer.strip():
            return FaithfulnessResult(
                score=1.0, supported=[], unsupported=[], is_faithful=True
            )

        prompt = _FAITHFULNESS_PROMPT.format(
            context=context[:3000],  # 防止超长
            answer=answer[:1500],
        )

        try:
            resp = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[faithfulness] LLM 调用失败: %s，跳过检测", exc)
            return FaithfulnessResult(
                score=1.0, supported=[], unsupported=[], is_faithful=True
            )

        supported, unsupported = self._parse_verdicts(raw)
        total = len(supported) + len(unsupported)
        score = len(supported) / total if total > 0 else 1.0

        return FaithfulnessResult(
            score=round(score, 4),
            supported=supported,
            unsupported=unsupported,
            is_faithful=score >= self.threshold,
        )
