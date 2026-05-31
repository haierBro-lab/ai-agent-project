"""
RAG 评估指标定义（Day 31）
============================

核心 Ragas 指标（简化定义，供 ragas_runner.py 使用）：

    1. Faithfulness（忠实度）
       答案中有多少陈述可以从检索上下文中推导出来。
       计算：SUPPORTED 句子数 / 总句子数

    2. Answer Relevancy（答案相关性）
       答案对原始问题的相关程度。
       计算：从答案反向生成多个问题，与原问题的余弦相似度均值

    3. Context Precision（上下文精确率）
       检索到的 chunks 中，有多少是真正相关的（参考 ground truth contexts）。
       计算：相关 chunk 数 / 总 chunk 数

    4. Context Recall（上下文召回率）
       ground truth contexts 中，有多少被检索到了。
       计算：检索到的相关 chunk 数 / ground truth 总 chunk 数

所有指标取值范围 [0, 1]，越高越好。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RAGMetrics:
    """单个样本的 RAG 评估结果。"""

    sample_id: str
    question: str

    # 核心指标
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None

    # 辅助信息
    answer: str = ""
    retrieved_context: str = ""
    error: str | None = None

    @property
    def overall_score(self) -> float | None:
        """可用指标的均值（忽略 None）。"""
        vals = [
            v for v in [
                self.faithfulness,
                self.answer_relevancy,
                self.context_precision,
                self.context_recall,
            ]
            if v is not None
        ]
        return sum(vals) / len(vals) if vals else None


@dataclass
class AggregateMetrics:
    """多样本聚合指标（均值 ± 标准差）。"""

    sample_count: int
    faithfulness_mean: float | None = None
    faithfulness_std: float | None = None
    answer_relevancy_mean: float | None = None
    answer_relevancy_std: float | None = None
    context_precision_mean: float | None = None
    context_precision_std: float | None = None
    context_recall_mean: float | None = None
    context_recall_std: float | None = None
    overall_mean: float | None = None
    error_count: int = 0

    @classmethod
    def from_samples(cls, samples: list[RAGMetrics]) -> "AggregateMetrics":
        """从样本列表计算聚合统计。"""
        import statistics

        def _agg(vals: list[float]) -> tuple[float | None, float | None]:
            clean = [v for v in vals if v is not None]
            if not clean:
                return None, None
            mean = statistics.mean(clean)
            std = statistics.stdev(clean) if len(clean) > 1 else 0.0
            return round(mean, 4), round(std, 4)

        faithfulness_vals = [s.faithfulness for s in samples]
        relevancy_vals = [s.answer_relevancy for s in samples]
        precision_vals = [s.context_precision for s in samples]
        recall_vals = [s.context_recall for s in samples]
        overall_vals = [s.overall_score for s in samples]

        f_mean, f_std = _agg(faithfulness_vals)
        r_mean, r_std = _agg(relevancy_vals)
        p_mean, p_std = _agg(precision_vals)
        rc_mean, rc_std = _agg(recall_vals)
        o_mean, _ = _agg(overall_vals)

        error_count = sum(1 for s in samples if s.error is not None)

        return cls(
            sample_count=len(samples),
            faithfulness_mean=f_mean,
            faithfulness_std=f_std,
            answer_relevancy_mean=r_mean,
            answer_relevancy_std=r_std,
            context_precision_mean=p_mean,
            context_precision_std=p_std,
            context_recall_mean=rc_mean,
            context_recall_std=rc_std,
            overall_mean=o_mean,
            error_count=error_count,
        )

    def to_dict(self) -> dict:
        """序列化为 dict（用于 JSON 报告）。"""
        return {
            "sample_count": self.sample_count,
            "error_count": self.error_count,
            "overall_mean": self.overall_mean,
            "faithfulness": {
                "mean": self.faithfulness_mean,
                "std": self.faithfulness_std,
            },
            "answer_relevancy": {
                "mean": self.answer_relevancy_mean,
                "std": self.answer_relevancy_std,
            },
            "context_precision": {
                "mean": self.context_precision_mean,
                "std": self.context_precision_std,
            },
            "context_recall": {
                "mean": self.context_recall_mean,
                "std": self.context_recall_std,
            },
        }
