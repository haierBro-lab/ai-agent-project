"""
Semantic Chunking（Day 23）
=============================

核心思想（2024+ 主流）：
    不按固定长度切，而是按**语义相似度变化**切——相邻句子 embedding
    余弦距离突变的位置作为断点。
    一段「话题转换」的地方自然成为 chunk 边界。

算法：
    1. 把文本分句（。！？.!? 优先）
    2. 每个句子（或 N 句滑窗）算 embedding
    3. 相邻句子算余弦距离
    4. 距离 > 阈值（默认 percentile 90）→ 标记为断点
    5. 在断点处分割成两个chunk

何时用：
    - 长文档结构松散（演讲稿 / 访谈 / 邮件正文），人为切句不准
    - 希望 chunk 内部语义内聚（embedding 检索效果更好）

何时不用：
    - 短文档（< 1000 字）：算了一堆 embedding 就为切几块，性价比低
    - embedding 成本敏感场景

性能注意：
    切块阶段就要调 N 次 embedding，是 7 种策略里最贵的。生产场景
    建议结合缓存（Day 32 GPTCache）。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Awaitable, Callable, Sequence

import numpy as np

from app.rag.parsers.base import ParsedDocument
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    make_chunk,
    register_strategy,
)

logger = logging.getLogger(__name__)

# 句子边界（中英混合）
_SENTENCE_PATTERN = re.compile(r"(?<=[。！？!?\.])\s+|(?<=[。！？])")

EmbedFn = Callable[[Sequence[str]], Awaitable[list[list[float]]]]


def _split_sentences(text: str) -> list[str]:
    """简易分句（不引入 spaCy/NLTK 重依赖）。"""
    parts = _SENTENCE_PATTERN.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离（1 - 余弦相似度）。"""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


async def _default_embed_fn(texts: Sequence[str]) -> list[list[float]]:
    """默认走项目的 OpenAI embedding。延迟 import 避免测试副作用。"""
    from app.rag.embeddings import embed_texts

    return await embed_texts(list(texts))


class SemanticChunkingStrategy(ChunkingStrategy):
    name = "semantic"
    label = "语义切块"
    description = "按相邻句子 embedding 余弦距离突变断点切；语义内聚最高，但切块成本最高"
    default_options = {
        "buffer_size": 1,         # 滑窗大小（多少句合并算 embedding）
        "breakpoint_percentile": 90,  # 距离百分位阈值
        "min_chunk_chars": 80,    # 单 chunk 最小长度
        "max_chunk_chars": 1500,  # 单 chunk 硬上限（超过强制切断）
    }

    def __init__(self, embed_fn: EmbedFn | None = None) -> None:
        # 允许测试注入 mock embed_fn
        self._embed_fn: EmbedFn = embed_fn or _default_embed_fn

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        buffer_size: int = 1,
        breakpoint_percentile: float = 90.0,
        min_chunk_chars: int = 80,
        max_chunk_chars: int = 1500,
        embed_fn: EmbedFn | None = None,
        **_: Any,
    ) -> list[Chunk]:
        embed = embed_fn or self._embed_fn

        chunks: list[Chunk] = []
        counter = 0

        for block in parsed.blocks:
            if not block.text.strip():
                continue

            sentences = _split_sentences(block.text)
            if len(sentences) <= 1:
                # 只一句话，直接当一个 chunk
                section_path = block.metadata.get("section_path", "")
                chunk = make_chunk(
                    chunk_index=counter,
                    raw_content=block.text,
                    section_path=section_path,
                    base_metadata={
                        **block.metadata,
                        "breakpoint_percentile": breakpoint_percentile,
                    },
                    strategy_name=self.name,
                )
                if chunk:
                    chunks.append(chunk)
                    counter += 1
                continue

            # 1. 滑窗合并（每句和前后各 buffer_size 句合并算 embedding）
            grouped = self._build_buffered(sentences, buffer_size)

            # 2. 算 embedding（一次性 batch，避免 N 次 API）
            try:
                vecs = await embed(grouped)
            except Exception as e:
                logger.warning(
                    "[semantic chunking] embed 失败 %s，回退按句切", e
                )
                vecs = None

            # 3. 找断点
            breakpoints = self._find_breakpoints(
                vecs, breakpoint_percentile
            ) if vecs else list(range(len(sentences)))

            # 4. 按断点合并 chunks，受 max_chunk_chars 约束
            counter = self._emit_chunks(
                sentences=sentences,
                breakpoints=breakpoints,
                block_meta=block.metadata,
                doc_meta=parsed.doc_meta,
                opts={
                    "buffer_size": buffer_size,
                    "breakpoint_percentile": breakpoint_percentile,
                },
                min_chunk_chars=min_chunk_chars,
                max_chunk_chars=max_chunk_chars,
                start_index=counter,
                out=chunks,
            )

        return chunks

    @staticmethod
    def _build_buffered(sentences: list[str], buffer_size: int) -> list[str]:
        """每句拼接前后 buffer_size 句，作为 embedding 输入。"""
        n = len(sentences)
        if buffer_size <= 0:
            return list(sentences)
        out: list[str] = []
        for i in range(n):
            lo = max(0, i - buffer_size)
            hi = min(n, i + buffer_size + 1)
            out.append(" ".join(sentences[lo:hi]))
        return out

    @staticmethod
    def _find_breakpoints(
        vectors: list[list[float]], percentile: float
    ) -> list[int]:
        """找断点 idx 列表，含最后一句作为闭合断点。"""
        if len(vectors) <= 1:
            return [0]
        arr = np.array(vectors, dtype=np.float32)
        distances = [
            _cosine_distance(arr[i], arr[i + 1]) for i in range(len(arr) - 1)
        ]
        if not distances:
            return [len(vectors) - 1]
        threshold = float(np.percentile(distances, percentile))
        breakpoints = [
            i for i, d in enumerate(distances) if d >= threshold
        ]
        # 最后一句永远是闭合断点
        if not breakpoints or breakpoints[-1] != len(vectors) - 1:
            breakpoints.append(len(vectors) - 1)
        return breakpoints

    @staticmethod
    def _emit_chunks(
        *,
        sentences: list[str],
        breakpoints: list[int],
        block_meta: dict[str, Any],
        doc_meta: dict[str, Any],
        opts: dict[str, Any],
        min_chunk_chars: int,
        max_chunk_chars: int,
        start_index: int,
        out: list[Chunk],
    ) -> int:
        """按断点 + max_chunk_chars 切块写入 out，返回新 counter。"""
        section_path = block_meta.get("section_path", "")
        base_meta = {**block_meta, **opts}
        if doc_meta.get("source_filename"):
            base_meta["source_filename"] = doc_meta["source_filename"]

        counter = start_index
        prev_end = -1
        for bp in breakpoints:
            piece = " ".join(sentences[prev_end + 1 : bp + 1]).strip()
            if not piece:
                prev_end = bp
                continue

            # 超长强制按 max_chunk_chars 截断（兜底，避免极端情况下切不开）
            for sub in _force_split(piece, max_chunk_chars):
                if len(sub) < min_chunk_chars and out:
                    # 太短就并入上一个 chunk（如果有）
                    last = out[-1]
                    last.content = f"{last.content}\n{sub}"
                    last.token_count = None  # 失效
                    continue
                chunk = make_chunk(
                    chunk_index=counter,
                    raw_content=sub,
                    section_path=section_path,
                    base_metadata=base_meta,
                    strategy_name="semantic",
                    min_length=min_chunk_chars,
                )
                if chunk is None:
                    continue
                out.append(chunk)
                counter += 1
            prev_end = bp

        return counter


def _force_split(text: str, max_chars: int) -> list[str]:
    """硬切：text 长度超过 max_chars 时按字符数硬拆。"""
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


register_strategy(SemanticChunkingStrategy())
