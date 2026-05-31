"""
Ground Truth 数据集管理（Day 31）
===================================

RAG 评估的核心数据结构：QA 对（question + reference_answer + ground_truth_contexts）。

数据源支持：
    1. JSON 文件（手工标注）
    2. 自动生成（LLM 从文档中抽取 QA 对，用于冷启动）

QA 对格式：
    {
        "question": "什么是 RRF？",
        "reference_answer": "RRF (Reciprocal Rank Fusion) 是一种多路检索融合算法...",
        "ground_truth_contexts": ["RRF 全称 Reciprocal Rank Fusion..."],
        "metadata": {"difficulty": "medium", "topic": "retrieval"}
    }
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class QASample:
    """单个评估样本：question + 期望答案 + 期望上下文。"""

    question: str
    reference_answer: str
    ground_truth_contexts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    sample_id: str = ""

    def __post_init__(self):
        if not self.sample_id:
            # 用 question 前 32 字符 hash 作 ID
            import hashlib
            self.sample_id = hashlib.md5(self.question.encode()).hexdigest()[:8]


@dataclass
class GroundTruthDataset:
    """QA 样本集合。"""

    samples: list[QASample]
    name: str = "default"
    version: str = "1.0"

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    @classmethod
    def from_json(cls, path: str | Path) -> "GroundTruthDataset":
        """从 JSON 文件加载（支持 list 或 {samples: [...]} 格式）。"""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Ground truth 文件不存在: {path}")

        with open(p, encoding="utf-8") as f:
            data = json.load(f)

        # 支持两种格式：直接 list 或 {name, version, samples}
        if isinstance(data, list):
            raw_samples = data
            name, version = p.stem, "1.0"
        else:
            raw_samples = data.get("samples", [])
            name = data.get("name", p.stem)
            version = data.get("version", "1.0")

        samples = [
            QASample(
                question=s["question"],
                reference_answer=s.get("reference_answer", ""),
                ground_truth_contexts=s.get("ground_truth_contexts", []),
                metadata=s.get("metadata", {}),
                sample_id=s.get("id", ""),
            )
            for s in raw_samples
        ]
        logger.info("[ground_truth] 加载 %d 个样本 from %s", len(samples), p)
        return cls(samples=samples, name=name, version=version)

    def to_json(self, path: str | Path) -> None:
        """保存到 JSON 文件。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "name": self.name,
            "version": self.version,
            "samples": [
                {
                    "id": s.sample_id,
                    "question": s.question,
                    "reference_answer": s.reference_answer,
                    "ground_truth_contexts": s.ground_truth_contexts,
                    "metadata": s.metadata,
                }
                for s in self.samples
            ],
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("[ground_truth] 保存 %d 个样本 to %s", len(self.samples), p)

    def split(self, ratio: float = 0.8) -> tuple["GroundTruthDataset", "GroundTruthDataset"]:
        """按比例划分 train/test 集。"""
        n = int(len(self.samples) * ratio)
        return (
            GroundTruthDataset(self.samples[:n], f"{self.name}_train", self.version),
            GroundTruthDataset(self.samples[n:], f"{self.name}_test", self.version),
        )


async def auto_generate_qa(
    document_texts: list[str],
    n_per_doc: int = 3,
    model: str = "gpt-4o-mini",
) -> GroundTruthDataset:
    """
    用 LLM 从文档文本自动生成 QA 对（冷启动用，无人工标注时）。

    Args:
        document_texts : 文档文本列表（每个 doc 生成 n_per_doc 个 QA）
        n_per_doc      : 每篇文档生成的 QA 数
        model          : 生成用 LLM

    Returns:
        GroundTruthDataset（可进一步人工审核后保存）
    """
    from openai import AsyncOpenAI
    from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
    import asyncio

    client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    sem = asyncio.Semaphore(3)

    async def _gen_for_doc(doc_text: str) -> list[QASample]:
        async with sem:
            prompt = (
                f"从以下文档生成 {n_per_doc} 个 QA 对，用于 RAG 系统评估。\n"
                f"输出 JSON 数组格式：\n"
                f'[{{"question": "...", "reference_answer": "...", "ground_truth_contexts": ["文档原文片段"]}}]\n\n'
                f"文档：\n{doc_text[:2000]}"
            )
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content.strip()
                items = json.loads(raw) if isinstance(json.loads(raw), list) else json.loads(raw).get("samples", [])
                return [
                    QASample(
                        question=item["question"],
                        reference_answer=item.get("reference_answer", ""),
                        ground_truth_contexts=item.get("ground_truth_contexts", [doc_text[:500]]),
                        metadata={"auto_generated": True},
                    )
                    for item in items
                ]
            except Exception as exc:  # noqa: BLE001
                logger.warning("[auto_qa] 生成失败 %s", exc)
                return []

    all_samples = []
    results = await asyncio.gather(*(_gen_for_doc(doc) for doc in document_texts))
    for r in results:
        all_samples.extend(r)

    logger.info("[auto_qa] 自动生成 %d 个 QA 样本", len(all_samples))
    return GroundTruthDataset(samples=all_samples, name="auto_generated")
