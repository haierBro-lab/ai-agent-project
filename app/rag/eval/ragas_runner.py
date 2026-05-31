"""
Ragas Runner（Day 31）
=======================

封装 Ragas 评估框架，对 RAG 管道的输出打指标分。

两种模式：
    1. ragas_mode=True（依赖 ragas 包）：用 ragas.evaluate()，指标更精确
    2. ragas_mode=False（fallback，无需 ragas）：用 LLM prompt 近似计算

指标覆盖：
    - Faithfulness         : 答案对上下文的忠实度
    - Answer Relevancy     : 答案对问题的相关性
    - Context Precision    : 检索精确率（有多少 chunk 真正有用）
    - Context Recall       : 检索召回率（ground truth 被覆盖了多少）
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from app.rag.eval.ground_truth import QASample
from app.rag.eval.metrics import RAGMetrics, AggregateMetrics

logger = logging.getLogger(__name__)


def _try_import_ragas() -> bool:
    """检测 ragas 包是否可用。"""
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        return False


class RagasRunner:
    """
    RAG 评估执行器。

    用法：
        runner = RagasRunner()
        metrics = await runner.evaluate_sample(sample, retrieved_chunks, answer)
        agg = await runner.evaluate_dataset(dataset, pipeline_fn)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        use_ragas: bool | None = None,  # None = 自动检测
    ) -> None:
        self._model = model
        self._use_ragas = _try_import_ragas() if use_ragas is None else use_ragas
        self._client = None
        logger.info(
            "[ragas_runner] 模式: %s",
            "ragas 库" if self._use_ragas else "LLM prompt fallback",
        )

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def evaluate_sample(
        self,
        sample: QASample,
        retrieved_chunks: list[Any],  # RetrievedChunk 列表
        answer: str,
    ) -> RAGMetrics:
        """对单个样本计算所有评估指标。"""
        retrieved_texts = [getattr(c, "content", str(c)) for c in retrieved_chunks]
        context_str = "\n---\n".join(retrieved_texts)

        metrics = RAGMetrics(
            sample_id=sample.sample_id,
            question=sample.question,
            answer=answer,
            retrieved_context=context_str[:500],  # 截取预览
        )

        try:
            if self._use_ragas:
                await self._eval_with_ragas(sample, retrieved_texts, answer, metrics)
            else:
                await self._eval_with_llm(sample, context_str, answer, metrics)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ragas_runner] 样本 %s 评估失败: %s", sample.sample_id, exc)
            metrics.error = str(exc)

        return metrics

    async def _eval_with_ragas(
        self,
        sample: QASample,
        retrieved_texts: list[str],
        answer: str,
        metrics: RAGMetrics,
    ) -> None:
        """使用 ragas 库计算指标（同步调用包装在 executor 里）。"""
        import ragas
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset

        data = {
            "question": [sample.question],
            "answer": [answer],
            "contexts": [retrieved_texts],
            "ground_truth": [sample.reference_answer],
        }
        dataset = Dataset.from_dict(data)

        # ragas.evaluate 是同步的，放到线程池避免阻塞
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            ),
        )
        df = result.to_pandas()
        row = df.iloc[0]
        metrics.faithfulness = float(row.get("faithfulness", 0))
        metrics.answer_relevancy = float(row.get("answer_relevancy", 0))
        metrics.context_precision = float(row.get("context_precision", 0))
        metrics.context_recall = float(row.get("context_recall", 0))

    async def _eval_with_llm(
        self,
        sample: QASample,
        context_str: str,
        answer: str,
        metrics: RAGMetrics,
    ) -> None:
        """用 LLM prompt 近似计算四个指标（不依赖 ragas 包）。"""
        # 并发计算四个指标
        results = await asyncio.gather(
            self._llm_faithfulness(context_str, answer),
            self._llm_answer_relevancy(sample.question, answer),
            self._llm_context_precision(sample.question, context_str, sample.ground_truth_contexts),
            self._llm_context_recall(context_str, sample.ground_truth_contexts),
            return_exceptions=True,
        )

        def _safe(r, default=0.5):
            return r if isinstance(r, float) else default

        metrics.faithfulness = _safe(results[0])
        metrics.answer_relevancy = _safe(results[1])
        metrics.context_precision = _safe(results[2])
        metrics.context_recall = _safe(results[3])

    async def _llm_faithfulness(self, context: str, answer: str) -> float:
        """用 LLM 评估答案对上下文的忠实度（0-1）。"""
        prompt = (
            f"评估以下答案对参考文档的忠实度（0.0-1.0）：\n"
            f"只返回小数，不要其他文字。\n\n"
            f"文档：{context[:1500]}\n\n答案：{answer[:800]}"
        )
        return await self._llm_score(prompt)

    async def _llm_answer_relevancy(self, question: str, answer: str) -> float:
        """用 LLM 评估答案对问题的相关性（0-1）。"""
        prompt = (
            f"评估以下答案对问题的相关性（0.0-1.0）：\n"
            f"只返回小数，不要其他文字。\n\n"
            f"问题：{question}\n\n答案：{answer[:800]}"
        )
        return await self._llm_score(prompt)

    async def _llm_context_precision(
        self, question: str, context: str, ground_truth_contexts: list[str]
    ) -> float:
        """评估检索精确率：检索到的内容有多少真正相关。"""
        gt_text = "\n".join(ground_truth_contexts[:3])
        prompt = (
            f"判断检索结果对回答该问题有多相关（0.0-1.0）：\n"
            f"只返回小数，不要其他文字。\n\n"
            f"问题：{question}\n\n"
            f"检索结果：{context[:1500]}\n\n"
            f"标准答案依据：{gt_text[:500]}"
        )
        return await self._llm_score(prompt)

    async def _llm_context_recall(
        self, context: str, ground_truth_contexts: list[str]
    ) -> float:
        """评估检索召回率：ground truth 中有多少被检索到了。"""
        if not ground_truth_contexts:
            return 1.0  # 无 ground truth，无法评估，默认满分

        gt_text = "\n".join(ground_truth_contexts[:3])
        prompt = (
            f"判断以下标准答案的信息，在检索结果中被覆盖了多少（0.0-1.0）：\n"
            f"只返回小数，不要其他文字。\n\n"
            f"标准答案依据：{gt_text[:500]}\n\n"
            f"检索结果：{context[:1500]}"
        )
        return await self._llm_score(prompt)

    async def _llm_score(self, prompt: str) -> float:
        """调用 LLM 并解析返回的浮点数（0-1）。"""
        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )
        text = resp.choices[0].message.content.strip()
        try:
            score = float(text.split()[0])
            return max(0.0, min(1.0, score))  # clamp [0, 1]
        except (ValueError, IndexError):
            return 0.5

    async def evaluate_dataset(
        self,
        samples: list[QASample],
        pipeline_fn,  # async fn(question: str) -> (chunks, answer)
        max_concurrency: int = 3,
    ) -> tuple[list[RAGMetrics], AggregateMetrics]:
        """
        对整个数据集跑评估。

        Args:
            samples       : QASample 列表
            pipeline_fn   : 接受 question 返回 (chunks, answer) 的协程函数
            max_concurrency: 并发控制

        Returns:
            (per_sample_metrics, aggregate_metrics)
        """
        sem = asyncio.Semaphore(max_concurrency)

        async def _eval_one(sample: QASample) -> RAGMetrics:
            async with sem:
                try:
                    chunks, answer = await pipeline_fn(sample.question)
                    return await self.evaluate_sample(sample, chunks, answer)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[ragas_runner] pipeline 调用失败 %s", exc)
                    return RAGMetrics(
                        sample_id=sample.sample_id,
                        question=sample.question,
                        error=str(exc),
                    )

        all_metrics = await asyncio.gather(*(_eval_one(s) for s in samples))
        agg = AggregateMetrics.from_samples(list(all_metrics))
        logger.info(
            "[ragas_runner] 评估完成: %d 样本, overall=%.3f",
            len(all_metrics),
            agg.overall_mean or 0,
        )
        return list(all_metrics), agg
