"""
Semantic Cache（Day 32）
========================

比 Embedding Cache 更进一步：缓存「语义相似的 query 的答案」。

原理：
    1. 对 incoming query 做 embedding
    2. 在缓存的 query embeddings 中搜索余弦相似度 >= threshold 的 query
    3. 找到 → 返回已缓存的答案（大幅减少 LLM 调用）
    4. 未找到 → 调真实管道 → 缓存结果

适用场景：
    - 用户反复问相似的问题（「什么是 RAG」「RAG 是什么」「RAG 的全称」）
    - 读多写少的知识库（文档不常更新）

不适用：
    - 时间敏感问题（「今天的新闻」）→ 答案会过期
    - 需要最新信息的查询 → 应跳过 semantic cache

实现简化版：
    内存 dict（生产应用应换成 Redis + HNSW）
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_SIMILARITY_THRESHOLD = 0.92
_DEFAULT_TTL = 3600  # 1 小时


def _cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度（假设向量已归一化则等于点积，这里做通用实现）。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class CachedEntry:
    """缓存条目。"""
    query: str
    embedding: list[float]
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0


class SemanticCache:
    """
    语义缓存：相似 query 复用答案。

    生产建议：entries 改用 Redis + vector similarity（如 Redis Stack）。
    """

    def __init__(
        self,
        similarity_threshold: float = _DEFAULT_SIMILARITY_THRESHOLD,
        ttl: int = _DEFAULT_TTL,
        max_entries: int = 500,
    ) -> None:
        """
        Args:
            similarity_threshold : 相似度 >= 此值才命中（越高要求越严格）
            ttl                  : 缓存条目有效期（秒）
            max_entries          : 最大缓存条目数（超出删最旧的）
        """
        self.threshold = similarity_threshold
        self.ttl = ttl
        self.max_entries = max_entries
        self._entries: list[CachedEntry] = []

        # 统计
        self._hits = 0
        self._misses = 0

    def _evict_expired(self) -> None:
        """删除过期条目。"""
        now = time.time()
        self._entries = [
            e for e in self._entries
            if now - e.created_at < self.ttl
        ]

    def _evict_if_full(self) -> None:
        """超出容量时删除最旧的条目。"""
        if len(self._entries) >= self.max_entries:
            self._entries = self._entries[len(self._entries) - self.max_entries + 1:]

    def lookup(self, query_embedding: list[float]) -> CachedEntry | None:
        """
        查找语义相似的缓存条目。

        Returns:
            命中时返回 CachedEntry，否则 None
        """
        self._evict_expired()

        best: CachedEntry | None = None
        best_score = 0.0

        for entry in self._entries:
            score = _cosine(query_embedding, entry.embedding)
            if score >= self.threshold and score > best_score:
                best_score = score
                best = entry

        if best:
            best.hit_count += 1
            self._hits += 1
            logger.debug(
                "[semantic_cache] 命中 (sim=%.3f): %s...", best_score, best.query[:30]
            )
        else:
            self._misses += 1

        return best

    def store(
        self,
        query: str,
        query_embedding: list[float],
        answer: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """存入新的 query → answer 对。"""
        self._evict_expired()
        self._evict_if_full()
        self._entries.append(
            CachedEntry(
                query=query,
                embedding=query_embedding,
                answer=answer,
                metadata=metadata or {},
            )
        )

    async def get_or_compute(
        self,
        query: str,
        embed_fn,   # async fn(text) -> list[float]
        compute_fn,  # async fn(query) -> str
    ) -> tuple[str, bool]:
        """
        缓存穿透：命中返回缓存答案，否则调 compute_fn 并缓存。

        Returns:
            (answer, from_cache: bool)
        """
        query_embedding = await embed_fn(query)
        entry = self.lookup(query_embedding)
        if entry is not None:
            return entry.answer, True

        answer = await compute_fn(query)
        self.store(query, query_embedding, answer)
        return answer, False

    def stats(self) -> dict:
        """返回缓存统计信息。"""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "threshold": self.threshold,
        }
