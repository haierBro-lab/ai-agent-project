"""
混合检索器：RRF 融合（Reciprocal Rank Fusion）（Day 24）
=========================================================

RRF 算法（2009 Cormack et al.）：
    score(d, D) = Σ_r  1 / (k + rank_r(d))

    其中：
        D   = 所有参与融合的检索器集合
        r   = 单个检索器
        k   = 常数（默认 60）——防止排名靠前的文档得分过高
        rank_r(d) = 文档 d 在检索器 r 中的排名（1-based）

为什么用 RRF 而不是加权分数融合？
    - 加权融合需要所有 retriever 的分数在同一量纲（dense 用 cosine 相似度，
      BM25 用 TF-IDF 权重，量纲完全不同）
    - RRF 只依赖排名（rank），天然归一化，不需要分数对齐
    - 实验证明 k=60 在大多数场景下效果最好（TREC 数据集基准）

父块回放（Parent-Child Expand）：
    检索到的 child chunk（level=1，小块）被 parent（level=0，大块）替换，
    给 LLM 更多上下文。实现逻辑：
        1. RRF 融合结果里，找所有 metadata.parent_chunk_index 不为 None 的
        2. 回查 DB 取 parent chunk 的 content 替换 child 的 content
        3. 去重（多个 child 指向同一 parent 时只保留一条）
"""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict

from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.rag.models import RagChunk
from app.rag.retrievers.base import (
    BaseRetriever,
    MetadataFilter,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

# RRF 超参数，60 是论文推荐值
_DEFAULT_K = 60


def rrf_fuse(
    retriever_results: list[list[RetrievedChunk]],
    *,
    k: int = _DEFAULT_K,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion 融合多路检索结果。

    Args:
        retriever_results : 多个 retriever 的结果列表（每个列表已按 score 降序）
        k                 : RRF 参数（默认 60）
        top_k             : 融合后返回的最大条数

    Returns:
        按 RRF 分数降序排列的 RetrievedChunk 列表；
        每条记录的 retriever 字段改写为 "hybrid"，score 为 RRF 分数
    """
    # chunk_id → RRF 累加分数
    rrf_scores: dict[int, float] = defaultdict(float)
    # chunk_id → 最佳 RetrievedChunk（保留 meta / content 等字段）
    best_chunks: dict[int, RetrievedChunk] = {}

    for results in retriever_results:
        for rank_idx, chunk in enumerate(results, start=1):
            rrf_score = 1.0 / (k + rank_idx)
            rrf_scores[chunk.chunk_id] += rrf_score
            # 如果同一 chunk 被多个 retriever 召回，保留分数最高的原始信息
            if chunk.chunk_id not in best_chunks or chunk.score > best_chunks[chunk.chunk_id].score:
                best_chunks[chunk.chunk_id] = chunk

    # 按 RRF 分数降序，取 top_k
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused: list[RetrievedChunk] = []
    for rank_idx, cid in enumerate(sorted_ids[:top_k], start=1):
        chunk = best_chunks[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                content=chunk.content,
                score=rrf_scores[cid],
                meta=chunk.meta,
                retriever="hybrid",
                rank=rank_idx,
            )
        )

    return fused


async def expand_to_parent(
    chunks: list[RetrievedChunk],
    db_session=None,
) -> list[RetrievedChunk]:
    """Parent-Child 展开：把 child chunk 替换成 parent chunk（更大上下文）。

    仅替换 metadata 中有 parent_chunk_index 字段的 child chunks。
    同一 parent 被多个 child 指向时去重（保留 RRF 分数最高的）。

    Args:
        chunks     : 待展开的 RetrievedChunk 列表
        db_session : 可选，外部传入的 AsyncSession（测试用）
    Returns:
        展开后的 chunk 列表（parent content 替换 child content）
    """
    # 找出有 parent_chunk_index 的 child chunks
    parent_map: dict[int, RetrievedChunk] = {}  # parent_chunk_index → child chunk（最高分）
    no_parent: list[RetrievedChunk] = []

    for chunk in chunks:
        parent_idx = chunk.meta.get("parent_chunk_index")
        if parent_idx is not None:
            # 同文档内的 parent 通过 chunk_index 定位
            key = (chunk.document_id, int(parent_idx))
            if key not in parent_map or chunk.score > parent_map[key].score:
                parent_map[key] = chunk
        else:
            no_parent.append(chunk)

    if not parent_map:
        return chunks

    # 查询所有 parent chunk 的内容
    parent_keys = list(parent_map.keys())  # (doc_id, chunk_index) 列表

    async def _fetch_parents(session):
        results: dict[tuple[int, int], str] = {}
        for doc_id, chunk_idx in parent_keys:
            row = await session.execute(
                select(RagChunk.content).where(
                    RagChunk.document_id == doc_id,
                    RagChunk.chunk_index == chunk_idx,
                    RagChunk.level == 0,
                )
            )
            content = row.scalar_one_or_none()
            if content:
                results[(doc_id, chunk_idx)] = content
        return results

    if db_session is not None:
        parent_contents = await _fetch_parents(db_session)
    else:
        async with AsyncSessionLocal() as db:
            parent_contents = await _fetch_parents(db)

    # 替换 content，展开后的 chunk 用 parent 内容
    expanded: list[RetrievedChunk] = list(no_parent)
    for key, child in parent_map.items():
        parent_content = parent_contents.get(key)
        expanded.append(
            RetrievedChunk(
                chunk_id=child.chunk_id,
                document_id=child.document_id,
                # parent 存在则替换，否则保留 child（降级）
                content=parent_content if parent_content else child.content,
                score=child.score,
                meta={**child.meta, "expanded_to_parent": parent_content is not None},
                retriever=child.retriever,
                rank=child.rank,
            )
        )

    # 按原 RRF 分数重新排序
    expanded.sort(key=lambda c: c.score, reverse=True)
    return expanded


class HybridRetriever(BaseRetriever):
    """混合检索器：并发跑 Dense + BM25，RRF 融合结果。

    不注册到 _RETRIEVERS（因为它依赖其他 retriever），
    而是作为上层搜索 API 的编排层直接使用。
    """

    name = "hybrid"
    label = "混合检索（Dense + BM25 + RRF）"

    def __init__(
        self,
        retrievers: list[BaseRetriever] | None = None,
        *,
        rrf_k: int = _DEFAULT_K,
        expand_parent: bool = True,
    ) -> None:
        """
        Args:
            retrievers    : 参与融合的检索器列表；None 时默认使用 dense + bm25
            rrf_k         : RRF 参数
            expand_parent : 是否把 child chunk 替换成 parent（更大上下文）
        """
        self._retrievers = retrievers
        self.rrf_k = rrf_k
        self.expand_parent = expand_parent

    def _get_retrievers(self) -> list[BaseRetriever]:
        """延迟取 retrievers（避免循环 import）。"""
        if self._retrievers is not None:
            return self._retrievers
        from app.rag.retrievers import get_retriever
        return [get_retriever("dense"), get_retriever("bm25")]

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """并发召回 + RRF 融合 + 可选 parent 展开。

        每个 sub-retriever 召回 top_k * 2 条（给 RRF 更多候选），
        融合后截取 top_k 条返回。
        """
        if filters is None:
            filters = MetadataFilter()

        retrievers = self._get_retrievers()
        sub_top_k = top_k * 2  # 每路多召一些候选

        # 并发执行所有 retriever
        all_results: list[list[RetrievedChunk]] = await asyncio.gather(
            *(r.retrieve(query, top_k=sub_top_k, filters=filters) for r in retrievers),
            return_exceptions=True,
        )

        # 过滤失败的 retriever（return_exceptions=True 保证不抛）
        valid_results: list[list[RetrievedChunk]] = []
        for i, res in enumerate(all_results):
            if isinstance(res, Exception):
                logger.warning(
                    "[hybrid] retriever %s 失败: %s",
                    retrievers[i].name, res,
                )
            else:
                valid_results.append(res)

        if not valid_results:
            return []

        # RRF 融合
        fused = rrf_fuse(valid_results, k=self.rrf_k, top_k=top_k)

        # Parent-Child 展开（可选）
        if self.expand_parent:
            fused = await expand_to_parent(fused)

        logger.debug(
            "[hybrid] query=%r top_k=%d 融合=%d",
            query[:30], top_k, len(fused),
        )
        return fused
