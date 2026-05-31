"""
Embedding 缓存（Day 32）
=========================

问题：每次检索都要对 query 做 embedding，当同一个（或相似的）query 被频繁调用时，
重复的 API 调用既慢又贵。

方案：
    1. 精确缓存（exact match）：key = normalize(text)，用 Redis 或内存
    2. 预算模式：内存 LRU（无 Redis 时降级）

缓存 key 设计：
    key = f"emb:v1:{model}:{sha256(normalized_text)[:16]}"

TTL：embedding 不会过期（模型不变的话），默认 7 天（防止模型升级后用旧向量）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from typing import Optional

logger = logging.getLogger(__name__)

_CACHE_VERSION = "v1"
_DEFAULT_TTL = 7 * 24 * 3600  # 7 天（秒）


def _normalize_text(text: str) -> str:
    """标准化文本：去首尾空格、统一 unicode NFC、小写。"""
    return unicodedata.normalize("NFC", text.strip()).lower()


def _cache_key(model: str, text: str) -> str:
    """生成缓存 key。"""
    h = hashlib.sha256(_normalize_text(text).encode()).hexdigest()[:16]
    return f"emb:{_CACHE_VERSION}:{model}:{h}"


class EmbeddingCache:
    """
    Embedding 缓存：优先 Redis，降级到内存 LRU。

    线程/协程安全：读写都在 asyncio event loop 中，内存操作是原子的。
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        ttl: int = _DEFAULT_TTL,
        max_memory_items: int = 1000,
    ) -> None:
        self._model = model
        self._ttl = ttl
        self._max_memory_items = max_memory_items
        self._memory_cache: dict[str, list[float]] = {}  # LRU 简化版（dict 有序）
        self._redis = None
        self._redis_available: Optional[bool] = None  # None = 未检测

    async def _get_redis(self):
        """懒加载 Redis 连接（失败则返回 None）。"""
        if self._redis_available is False:
            return None
        if self._redis is not None:
            return self._redis
        try:
            import redis.asyncio as aioredis
            from app.config import REDIS_URL
            self._redis = await aioredis.from_url(
                REDIS_URL, encoding="utf-8", decode_responses=True
            )
            await self._redis.ping()
            self._redis_available = True
            logger.debug("[emb_cache] Redis 连接成功")
        except Exception as exc:  # noqa: BLE001
            logger.info("[emb_cache] Redis 不可用 (%s)，使用内存缓存", exc)
            self._redis_available = False
            self._redis = None
        return self._redis

    async def get(self, text: str) -> list[float] | None:
        """获取缓存的 embedding，未命中返回 None。"""
        key = _cache_key(self._model, text)

        # 先查 Redis
        redis = await self._get_redis()
        if redis is not None:
            try:
                raw = await redis.get(key)
                if raw:
                    logger.debug("[emb_cache] Redis 命中: %s", key[-8:])
                    return json.loads(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[emb_cache] Redis 读取失败: %s", exc)

        # 再查内存
        if key in self._memory_cache:
            # LRU：访问时移到末尾
            vec = self._memory_cache.pop(key)
            self._memory_cache[key] = vec
            logger.debug("[emb_cache] 内存命中: %s", key[-8:])
            return vec

        return None

    async def set(self, text: str, embedding: list[float]) -> None:
        """写入缓存。"""
        key = _cache_key(self._model, text)

        # 写 Redis
        redis = await self._get_redis()
        if redis is not None:
            try:
                await redis.setex(key, self._ttl, json.dumps(embedding))
            except Exception as exc:  # noqa: BLE001
                logger.warning("[emb_cache] Redis 写入失败: %s", exc)

        # 写内存（LRU eviction）
        if len(self._memory_cache) >= self._max_memory_items:
            # 删除最旧（dict 最前面）的 key
            oldest = next(iter(self._memory_cache))
            del self._memory_cache[oldest]
        self._memory_cache[key] = embedding

    async def get_or_embed(
        self,
        text: str,
        embed_fn,  # async fn(text) -> list[float]
    ) -> list[float]:
        """
        缓存穿透：命中返回缓存，未命中则调 embed_fn 并缓存结果。

        Args:
            text     : 待嵌入文本
            embed_fn : 实际调用 embedding API 的协程函数

        Returns:
            embedding 向量
        """
        cached = await self.get(text)
        if cached is not None:
            return cached

        vec = await embed_fn(text)
        await self.set(text, vec)
        return vec

    def cache_stats(self) -> dict:
        """返回当前内存缓存统计（Redis 统计需额外调用）。"""
        return {
            "memory_items": len(self._memory_cache),
            "redis_available": self._redis_available,
            "model": self._model,
        }
