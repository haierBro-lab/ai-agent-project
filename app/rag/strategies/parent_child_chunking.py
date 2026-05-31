"""
Parent-Child Chunking（Day 23）
=================================

经典 RAG trick：
    检索时用「小块」（精准命中），但喂给 LLM 用「大块」（保留上下文）。

实现：
    - 大块（parent）：~ 1500 字符
    - 小块（child）： ~ 400 字符，每个 child 标记 parent_chunk_index
    - 持久化时同时存两层：parent + children
    - 检索阶段（Day 24）只搜 children，命中后用 parent_chunk_index 回查 parent

何时用：
    - 长文档（论文 / 法律条款 / 长 PDF）
    - 答案需要较大上下文才能 cite

metadata 约定：
    level             : 0 = parent（大块） / 1 = child（小块）
    parent_chunk_index: 仅 child 有，指向所属 parent 的 chunk_index
"""
from __future__ import annotations

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.parsers.base import ParsedDocument
from app.rag.strategies.base import (
    Chunk,
    ChunkingStrategy,
    make_chunk,
    register_strategy,
)


class ParentChildChunkingStrategy(ChunkingStrategy):
    name = "parent_child"
    label = "Parent-Child 双层切块"
    description = "大块当上下文 + 小块做检索；命中小块后回放大块给 LLM"
    default_options = {
        "parent_size": 1500,
        "child_size": 400,
        "child_overlap": 40,
    }

    async def chunk(
        self,
        parsed: ParsedDocument,
        *,
        parent_size: int = 1500,
        child_size: int = 400,
        child_overlap: int = 40,
        **_: Any,
    ) -> list[Chunk]:
        if child_size >= parent_size:
            raise ValueError(
                f"child_size({child_size}) 必须小于 parent_size({parent_size})"
            )

        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=0,  # parent 之间不要重叠，避免回放重复
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
        )

        chunks: list[Chunk] = []
        counter = 0

        for block in parsed.blocks:
            if not block.text.strip():
                continue

            section_path = block.metadata.get("section_path", "")
            base_meta_block = dict(block.metadata)
            if parsed.doc_meta.get("source_filename"):
                base_meta_block["source_filename"] = parsed.doc_meta[
                    "source_filename"
                ]

            for parent_text in parent_splitter.split_text(block.text):
                # 1. 写 parent
                parent_index = counter
                parent_chunk = make_chunk(
                    chunk_index=parent_index,
                    raw_content=parent_text,
                    section_path=section_path,
                    base_metadata={**base_meta_block, "parent_size": parent_size},
                    strategy_name=self.name,
                    extra_meta={"level": 0, "role": "parent"},
                )
                if parent_chunk is None:
                    continue
                chunks.append(parent_chunk)
                counter += 1

                # 2. 切出 children，逐个挂 parent_chunk_index
                for child_text in child_splitter.split_text(parent_text):
                    child_chunk = make_chunk(
                        chunk_index=counter,
                        raw_content=child_text,
                        section_path=section_path,
                        base_metadata={
                            **base_meta_block,
                            "child_size": child_size,
                            "child_overlap": child_overlap,
                        },
                        strategy_name=self.name,
                        extra_meta={
                            "level": 1,
                            "role": "child",
                            "parent_chunk_index": parent_index,
                        },
                    )
                    if child_chunk is None:
                        continue
                    chunks.append(child_chunk)
                    counter += 1

        return chunks


register_strategy(ParentChildChunkingStrategy())
