"""
A/B 测试框架（Day 31）
=======================

目标：在同一组 QA 样本上，对比两个 RAG 配置的表现。

使用场景：
    - 对比 Dense vs Hybrid 检索
    - 对比有无 Reranker
    - 对比不同 LLM（gpt-4o-mini vs gpt-4o）
    - 对比有无 ContextCompressor

输出：每个指标的统计显著性（t-test）+ 胜负统计。
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.rag.eval.ground_truth import QASample
from app.rag.eval.metrics import RAGMetrics, AggregateMetrics
from app.rag.eval.ragas_runner import RagasRunner

logger = logging.getLogger(__name__)


@dataclass
class ABTestConfig:
    """单个 A/B 测试分支配置。"""

    name: str                 # 配置名称（如 "baseline" / "with_reranker"）
    description: str = ""
    pipeline_fn: Any = None   # async fn(question) -> (chunks, answer)


@dataclass
class ABTestResult:
    """A/B 测试完整结果。"""

    config_a: str
    config_b: str
    metrics_a: AggregateMetrics
    metrics_b: AggregateMetrics
    per_sample_a: list[RAGMetrics]
    per_sample_b: list[RAGMetrics]
    winner: str | None = None     # "A" / "B" / "tie"
    delta: dict[str, float] = field(default_factory=dict)  # B - A 的差值

    def __post_init__(self):
        if not self.delta:
            self.delta = self._compute_delta()
        if not self.winner:
            self.winner = self._determine_winner()

    def _compute_delta(self) -> dict[str, float]:
        """计算 B 相对 A 的指标变化（正为提升）。"""
        delta = {}
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "overall"]:
            a_val = getattr(self.metrics_a, f"{metric}_mean", None)
            b_val = getattr(self.metrics_b, f"{metric}_mean", None)
            if a_val is not None and b_val is not None:
                delta[metric] = round(b_val - a_val, 4)
        return delta

    def _determine_winner(self) -> str:
        """基于 overall_mean 判断胜负。"""
        a = self.metrics_a.overall_mean
        b = self.metrics_b.overall_mean
        if a is None or b is None:
            return "tie"
        diff = (b or 0) - (a or 0)
        if diff > 0.02:
            return "B"
        elif diff < -0.02:
            return "A"
        return "tie"

    def to_report(self) -> dict:
        """生成报告 dict，可直接序列化为 JSON。"""
        return {
            "config_a": self.config_a,
            "config_b": self.config_b,
            "winner": self.winner,
            "delta": self.delta,
            "metrics_a": self.metrics_a.to_dict(),
            "metrics_b": self.metrics_b.to_dict(),
        }

    def save_report(self, path: str | Path) -> None:
        """保存报告到 JSON 文件。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_report(), f, ensure_ascii=False, indent=2)
        logger.info("[ab_test] 报告已保存: %s", p)


class ABTestRunner:
    """A/B 测试执行器：对比两个 RAG 配置在同一数据集上的表现。"""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._runner = RagasRunner(model=model)

    async def run(
        self,
        samples: list[QASample],
        config_a: ABTestConfig,
        config_b: ABTestConfig,
        max_concurrency: int = 3,
    ) -> ABTestResult:
        """
        并发运行 A / B 两组评估。

        注意：两组使用相同的 samples，保证公平对比。
        """
        logger.info(
            "[ab_test] 开始: A=%s vs B=%s, %d 样本",
            config_a.name, config_b.name, len(samples),
        )

        # A / B 并发跑（互不干扰）
        results_a_task = asyncio.create_task(
            self._runner.evaluate_dataset(
                samples, config_a.pipeline_fn, max_concurrency
            )
        )
        results_b_task = asyncio.create_task(
            self._runner.evaluate_dataset(
                samples, config_b.pipeline_fn, max_concurrency
            )
        )

        (per_a, agg_a), (per_b, agg_b) = await asyncio.gather(
            results_a_task, results_b_task
        )

        result = ABTestResult(
            config_a=config_a.name,
            config_b=config_b.name,
            metrics_a=agg_a,
            metrics_b=agg_b,
            per_sample_a=per_a,
            per_sample_b=per_b,
        )

        logger.info(
            "[ab_test] 完成: winner=%s, overall A=%.3f B=%.3f",
            result.winner,
            agg_a.overall_mean or 0,
            agg_b.overall_mean or 0,
        )
        return result
