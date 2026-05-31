"""
Day 31：RAG 评估层测试
=======================

覆盖：GroundTruthDataset / RAGMetrics / RagasRunner / ABTestRunner
所有 LLM 调用和 ragas 包全部 mock。
"""
from __future__ import annotations

import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.rag.eval.ground_truth import QASample, GroundTruthDataset
from app.rag.eval.metrics import RAGMetrics, AggregateMetrics


# ─── GroundTruthDataset ───────────────────────────────────────────────────────

class TestGroundTruthDataset:

    def test_load_from_json_list_format(self, tmp_path):
        """加载 list 格式的 JSON ground truth。"""
        data = [
            {
                "question": "什么是 RAG？",
                "reference_answer": "检索增强生成",
                "ground_truth_contexts": ["RAG 全称..."],
            }
        ]
        f = tmp_path / "test.json"
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        dataset = GroundTruthDataset.from_json(f)
        assert len(dataset) == 1
        assert dataset.samples[0].question == "什么是 RAG？"

    def test_load_from_json_dict_format(self, tmp_path):
        """加载 {name, samples} 格式的 JSON ground truth。"""
        data = {
            "name": "test_ds",
            "version": "2.0",
            "samples": [
                {"question": "BM25 是什么？", "reference_answer": "一种稀疏检索算法"}
            ],
        }
        f = tmp_path / "test.json"
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        dataset = GroundTruthDataset.from_json(f)
        assert dataset.name == "test_ds"
        assert dataset.version == "2.0"
        assert len(dataset) == 1

    def test_save_and_reload(self, tmp_path):
        """保存后重新加载，数据不丢失。"""
        original = GroundTruthDataset(
            samples=[
                QASample(
                    question="Test Q",
                    reference_answer="Test A",
                    ground_truth_contexts=["context 1"],
                )
            ],
            name="test",
        )
        f = tmp_path / "saved.json"
        original.to_json(f)

        reloaded = GroundTruthDataset.from_json(f)
        assert len(reloaded) == 1
        assert reloaded.samples[0].question == "Test Q"
        assert reloaded.samples[0].ground_truth_contexts == ["context 1"]

    def test_split_ratio(self):
        """split() 按指定比例划分。"""
        samples = [QASample(question=f"q{i}", reference_answer=f"a{i}") for i in range(10)]
        ds = GroundTruthDataset(samples=samples)

        train, test = ds.split(ratio=0.8)
        assert len(train) == 8
        assert len(test) == 2

    def test_file_not_found_raises(self):
        """不存在的文件应抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            GroundTruthDataset.from_json("/nonexistent/path.json")

    def test_sample_id_auto_generated(self):
        """未提供 id 时自动用 MD5 生成。"""
        sample = QASample(question="Test question", reference_answer="Answer")
        assert len(sample.sample_id) == 8  # MD5 前 8 位
        assert sample.sample_id != ""


# ─── AggregateMetrics ─────────────────────────────────────────────────────────

class TestAggregateMetrics:

    def test_from_samples_computes_mean(self):
        """均值计算正确。"""
        samples = [
            RAGMetrics("id1", "q1", faithfulness=0.8, answer_relevancy=0.9),
            RAGMetrics("id2", "q2", faithfulness=0.6, answer_relevancy=0.7),
        ]
        agg = AggregateMetrics.from_samples(samples)
        assert agg.faithfulness_mean == pytest.approx(0.7)
        assert agg.answer_relevancy_mean == pytest.approx(0.8)

    def test_none_values_ignored_in_mean(self):
        """None 值不参与均值计算。"""
        samples = [
            RAGMetrics("id1", "q1", faithfulness=0.8, answer_relevancy=None),
            RAGMetrics("id2", "q2", faithfulness=0.6, answer_relevancy=0.7),
        ]
        agg = AggregateMetrics.from_samples(samples)
        # faithfulness 有两个值 → 均值 0.7
        assert agg.faithfulness_mean == pytest.approx(0.7)
        # answer_relevancy 只有一个非 None 值
        assert agg.answer_relevancy_mean == pytest.approx(0.7)

    def test_error_count(self):
        """error_count 统计正确。"""
        samples = [
            RAGMetrics("id1", "q1", error="timeout"),
            RAGMetrics("id2", "q2"),
            RAGMetrics("id3", "q3", error="api_error"),
        ]
        agg = AggregateMetrics.from_samples(samples)
        assert agg.error_count == 2

    def test_overall_score_is_mean_of_available(self):
        """overall_score 是可用指标的均值。"""
        m = RAGMetrics(
            "id", "q",
            faithfulness=0.8,
            answer_relevancy=0.6,
            context_precision=None,
            context_recall=None,
        )
        assert m.overall_score == pytest.approx(0.7)


# ─── RagasRunner ─────────────────────────────────────────────────────────────

class TestRagasRunner:

    @pytest.mark.asyncio
    async def test_llm_fallback_mode_computes_metrics(self):
        """use_ragas=False 时，用 LLM 近似计算指标。"""
        from app.rag.eval.ragas_runner import RagasRunner
        from app.rag.retrievers.base import RetrievedChunk

        sample = QASample(
            question="什么是 RRF？",
            reference_answer="RRF 是 Reciprocal Rank Fusion",
        )
        chunks = [RetrievedChunk(1, 1, "RRF 是一种融合算法", 0.8, {}, "dense", 1)]

        runner = RagasRunner(use_ragas=False)

        # mock _llm_score 返回固定值 0.8
        with patch.object(runner, "_llm_score", new=AsyncMock(return_value=0.8)):
            metrics = await runner.evaluate_sample(sample, chunks, "RRF 是融合算法")

        assert metrics.faithfulness == pytest.approx(0.8)
        assert metrics.answer_relevancy == pytest.approx(0.8)
        assert metrics.error is None

    @pytest.mark.asyncio
    async def test_pipeline_exception_returns_error_metrics(self):
        """pipeline_fn 抛异常时，返回带 error 的 RAGMetrics。"""
        from app.rag.eval.ragas_runner import RagasRunner

        sample = QASample(question="test q", reference_answer="test a")

        async def bad_pipeline(q):
            raise RuntimeError("pipeline failed")

        runner = RagasRunner(use_ragas=False)
        _, agg = await runner.evaluate_dataset([sample], bad_pipeline)

        assert agg.error_count == 1

    @pytest.mark.asyncio
    async def test_llm_score_clamps_to_0_1(self):
        """LLM 返回超出范围的值时应被 clamp 到 [0, 1]。"""
        from app.rag.eval.ragas_runner import RagasRunner

        runner = RagasRunner(use_ragas=False)

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_llm_resp("1.5")  # 超出范围
        )

        with patch.object(runner, "_get_client", return_value=mock_client):
            score = await runner._llm_score("some prompt")

        assert score == 1.0  # clamp 到 1.0


def _mock_llm_resp(content: str):
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp
