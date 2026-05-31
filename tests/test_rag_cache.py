"""
Day 32：RAG 缓存层测试
=======================

覆盖：EmbeddingCache（内存 LRU）/ SemanticCache（余弦相似度命中）
不测试 Redis（需要真实基础设施），只测内存路径。
"""
from __future__ import annotations

import math
import pytest
from unittest.mock import AsyncMock, patch


# ─── EmbeddingCache ───────────────────────────────────────────────────────────

class TestEmbeddingCache:

    @pytest.mark.asyncio
    async def test_miss_then_hit(self):
        """第一次 miss，set 后第二次 hit。"""
        from app.rag.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache(model="test-model")
        cache._redis_available = False  # 强制内存路径

        assert await cache.get("hello") is None

        vec = [0.1, 0.2, 0.3]
        await cache.set("hello", vec)
        assert await cache.get("hello") == vec

    @pytest.mark.asyncio
    async def test_normalize_same_key(self):
        """相同文本的大小写 / 首尾空格变体应命中同一个 key。"""
        from app.rag.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache()
        cache._redis_available = False

        vec = [1.0, 0.0]
        await cache.set("Hello World ", vec)
        result = await cache.get("  hello world")
        assert result == vec

    @pytest.mark.asyncio
    async def test_lru_eviction(self):
        """超出 max_memory_items 时，最旧的条目被淘汰。"""
        from app.rag.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache(max_memory_items=3)
        cache._redis_available = False

        for i in range(4):
            await cache.set(f"text_{i}", [float(i)])

        # text_0 是最旧的，应被淘汰
        assert await cache.get("text_0") is None
        # text_1/2/3 保留
        assert await cache.get("text_3") == [3.0]

    @pytest.mark.asyncio
    async def test_get_or_embed_caches_result(self):
        """get_or_embed 调用 embed_fn 一次，第二次直接返回缓存。"""
        from app.rag.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache()
        cache._redis_available = False

        call_count = 0

        async def fake_embed(text):
            nonlocal call_count
            call_count += 1
            return [0.5, 0.5]

        await cache.get_or_embed("query", fake_embed)
        await cache.get_or_embed("query", fake_embed)  # 第二次应命中缓存

        assert call_count == 1


# ─── SemanticCache ────────────────────────────────────────────────────────────

def _unit_vec(n: int, dim: int = 4) -> list[float]:
    """构造 dim 维单位向量（第 n 维为 1，其余为 0）。"""
    v = [0.0] * dim
    v[n % dim] = 1.0
    return v


class TestSemanticCache:

    def test_exact_match_hits(self):
        """完全相同的 embedding 应命中缓存。"""
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(similarity_threshold=0.9)
        vec = _unit_vec(0)

        cache.store("什么是 RAG？", vec, "RAG 是检索增强生成")
        entry = cache.lookup(vec)
        assert entry is not None
        assert entry.answer == "RAG 是检索增强生成"

    def test_similar_query_hits(self):
        """相似但不完全相同的 embedding 在阈值内应命中。"""
        from app.rag.cache.semantic_cache import SemanticCache

        # threshold=0.9，两个向量余弦 0.95
        cache = SemanticCache(similarity_threshold=0.9)
        a = [1.0, 0.0, 0.0, 0.0]
        b = [0.98, 0.20, 0.0, 0.0]  # 与 a 接近

        norm_b = math.sqrt(0.98**2 + 0.20**2)
        b = [x / norm_b for x in b]  # 归一化

        cache.store("query a", a, "answer a")
        entry = cache.lookup(b)
        assert entry is not None

    def test_dissimilar_query_misses(self):
        """不相似的 embedding 不应命中。"""
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(similarity_threshold=0.9)
        cache.store("query a", _unit_vec(0), "answer a")

        # 正交向量，余弦相似度 = 0
        entry = cache.lookup(_unit_vec(1))
        assert entry is None

    def test_ttl_expiry(self):
        """过期条目不应被命中。"""
        import time
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(ttl=1)  # 1 秒 TTL
        vec = _unit_vec(0)
        cache.store("q", vec, "answer")

        # 手动设置 created_at 到过去
        cache._entries[0].created_at = time.time() - 10  # 10 秒前

        entry = cache.lookup(vec)
        assert entry is None

    def test_max_entries_eviction(self):
        """超出 max_entries 时旧条目被淘汰。"""
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(max_entries=3)
        for i in range(4):
            cache.store(f"q{i}", _unit_vec(i), f"a{i}")

        # 应该只有 3 条记录
        assert len(cache._entries) == 3

    def test_hit_rate_statistics(self):
        """统计 hit_rate 计算正确。"""
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(similarity_threshold=0.9)
        vec = _unit_vec(0)
        cache.store("q", vec, "answer")

        cache.lookup(vec)   # hit
        cache.lookup(vec)   # hit
        cache.lookup(_unit_vec(1))  # miss

        stats = cache.stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["hit_rate"] == pytest.approx(2 / 3, rel=1e-3)

    @pytest.mark.asyncio
    async def test_get_or_compute_returns_cache_flag(self):
        """get_or_compute 返回 (answer, from_cache) 元组。"""
        from app.rag.cache.semantic_cache import SemanticCache

        cache = SemanticCache(similarity_threshold=0.9)
        vec = _unit_vec(0)

        async def fake_embed(text):
            return vec

        async def fake_compute(q):
            return "computed answer"

        # 第一次 miss → compute
        answer, from_cache = await cache.get_or_compute("q", fake_embed, fake_compute)
        assert answer == "computed answer"
        assert from_cache is False

        # 第二次 hit → from_cache
        answer2, from_cache2 = await cache.get_or_compute("q", fake_embed, fake_compute)
        assert answer2 == "computed answer"
        assert from_cache2 is True
