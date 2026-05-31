"""
Hierarchical Chunking（Day 23）
=================================

多层金字塔：
    Level 0  · leaf chunk        ：原文小块（用于精准命中）
    Level 1  · section_summary   ：每个 section 的 LLM 摘要（中粒度）
    Level 2  · doc_summary       ：整篇文档的 LLM 摘要（宏观）

何时用：
    - 长文档（论文 / 法律 / 技术手册）
    - 多种问法：「这一节讲了什么」 vs 「整篇文档的核心观点」
    - 检索时按问题粒度选择 level（Day 24-25 实现）

实现注意：
    - LLM 调用可注入（生产用 OpenAI，测试 mock 走截断）
    - leaves 复用 Recursive 策略，避免重复造轮子
    - section 边界依赖 parser 提供的 section_path——没有 section_path
      就只产生 leaf + doc_summary 两层

成本：
    每个 section + doc 各一次 LLM 调用，写入 30 个 section 的文档
    会调 31 次 LLM。生产建议加缓存（Day 32）。
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from app.rag.parsers.base import ParsedDocument, ParsedBlock
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    make_chunk,
    register_strategy,
)
from app.rag.strategies.recursive_chunking import RecursiveChunkingStrategy

logger = logging.getLogger(__name__)

# summary 函数签名：(section_text, target_length) -> summary_text
SummarizeFn = Callable[[str, int], Awaitable[str]]


async def _default_summarize_fn(text: str, target_length: int = 200) -> str:
    """默认摘要：调 OpenAI 生成。

    本项目不强制依赖摘要——失败/未配置 API key 时回退到「截断 + ...」，
    保证流水线不挂。
    """
    text = text.strip()
    if not text:
        return ""
    try:
        from openai import AsyncOpenAI

        from app.config import OPENAI_API_KEY, OPENAI_BASE_URL

        client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"你是中文摘要助手。请把用户提供的文本压缩到 ~{target_length} 字以内，"
                        "保留关键事实、数字、结论。直接输出摘要，不要客套话。"
                    ),
                },
                {"role": "user", "content": text[:8000]},  # 上下文兜底
            ],
            temperature=0.3,
            max_tokens=400,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:  # pragma: no cover
        logger.warning(
            "[hierarchical] LLM summary 失败 %s，回退截断", e
        )
        return text[:target_length] + ("..." if len(text) > target_length else "")


class HierarchicalChunkingStrategy(ChunkingStrategy):
    name = "hierarchical"
    label = "层级摘要切块"
    description = "leaf + section_summary + doc_summary 三层金字塔；按问题粒度选 level 检索"
    default_options = {
        "leaf_chunk_size": 500,
        "leaf_chunk_overlap": 50,
        "section_summary_length": 200,
        "doc_summary_length": 400,
    }

    def __init__(self, summarize_fn: SummarizeFn | None = None) -> None:
        self._summarize_fn: SummarizeFn = summarize_fn or _default_summarize_fn

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        leaf_chunk_size: int = 500,
        leaf_chunk_overlap: int = 50,
        section_summary_length: int = 200,
        doc_summary_length: int = 400,
        summarize_fn: SummarizeFn | None = None,
        **_: Any,
    ) -> list[Chunk]:
        summarize = summarize_fn or self._summarize_fn

        # 1. 先用 Recursive 切 leaf chunks
        leaf_strategy = RecursiveChunkingStrategy()
        leaves = await leaf_strategy.chunk(
            parsed,
            chunk_size=leaf_chunk_size,
            chunk_overlap=leaf_chunk_overlap,
        )
        # 重新打 leaf 标签
        for c in leaves:
            c.metadata["level"] = 0
            c.metadata["role"] = "leaf"
            c.metadata["strategy"] = self.name

        chunks: list[Chunk] = list(leaves)
        counter = len(chunks)

        # 2. 按 section_path 聚合 leaves，每个 section 生成 summary
        sections: dict[str, list[ParsedBlock]] = {}
        for block in parsed.blocks:
            sp = block.metadata.get("section_path", "")
            sections.setdefault(sp, []).append(block)

        for section_path, blocks in sections.items():
            if not section_path:  # 没有标题的零碎段不做 section summary
                continue
            section_text = "\n\n".join(b.text for b in blocks if b.text.strip())
            if len(section_text) < section_summary_length:
                # section 本身就不长，做 summary 没意义
                continue

            try:
                summary = await summarize(section_text, section_summary_length)
            except Exception as e:
                logger.warning(
                    "[hierarchical] section=%s summary 失败 %s", section_path, e
                )
                summary = section_text[:section_summary_length] + "..."

            base_meta = {"section_path": section_path}
            if parsed.doc_meta.get("source_filename"):
                base_meta["source_filename"] = parsed.doc_meta[
                    "source_filename"
                ]
            chunk = make_chunk(
                chunk_index=counter,
                raw_content=summary,
                section_path=section_path,
                base_metadata=base_meta,
                strategy_name=self.name,
                extra_meta={"level": 1, "role": "section_summary"},
                min_length=10,  # summary 短没关系
            )
            if chunk:
                chunks.append(chunk)
                counter += 1

        # 3. 整篇文档摘要
        full_text = "\n\n".join(b.text for b in parsed.blocks if b.text.strip())
        if full_text:
            try:
                doc_summary = await summarize(full_text, doc_summary_length)
            except Exception as e:
                logger.warning("[hierarchical] doc summary 失败 %s", e)
                doc_summary = full_text[:doc_summary_length] + "..."
            base_meta = {"section_path": "(全文)"}
            if parsed.doc_meta.get("source_filename"):
                base_meta["source_filename"] = parsed.doc_meta[
                    "source_filename"
                ]
            if parsed.title:
                base_meta["doc_title"] = parsed.title
            chunk = make_chunk(
                chunk_index=counter,
                raw_content=doc_summary,
                section_path="(全文)",
                base_metadata=base_meta,
                strategy_name=self.name,
                extra_meta={"level": 2, "role": "doc_summary"},
                min_length=10,
            )
            if chunk:
                chunks.append(chunk)
                counter += 1

        return chunks


register_strategy(HierarchicalChunkingStrategy())
