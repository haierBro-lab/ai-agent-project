"""
Embedding 服务（Day 22）
=========================

职责：
    - 批量调 OpenAI Embedding API（text-embedding-3-small, 1536 维）
    - 指数退避重试（tenacity）
    - 单批最大 64 条，避免 token 限额

降级策略（Day 32 完整实现）：
    - 模型不可用 → 临时缓存到 Redis，下次重放
    - 永久失败 → 落 DLQ 表

为什么默认 text-embedding-3-small 而不是 large？
    - small 1536 维，效果接近 large 但价格 1/6（$0.02 / 1M tokens）
    - 学习项目优先成本，生产再切 large 评估
"""
from __future__ import annotations

import asyncio
from typing import Iterable

from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
DEFAULT_BATCH_SIZE = 64
DEFAULT_CONCURRENCY = 4  # 并发批数（OpenAI 速率限制下安全值）

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    return _client


async def _embed_one_batch(texts: list[str]) -> list[list[float]]:
    """单批 embedding，带指数退避重试。"""
    async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type(Exception),
            reraise=True,
    ):
        with attempt:
            client = _get_client()
            resp = await client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
            )
            return [d.embedding for d in resp.data]
    return []  # type: ignore[unreachable]


async def embed_texts(
        texts: Iterable[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        concurrency: int = DEFAULT_CONCURRENCY,
) -> list[list[float]]:
    """批量 embedding，返回与输入顺序一致的向量列表。

    使用 asyncio.Semaphore 控制并发，避免 OpenAI 速率限流。
    """
    text_list = list(texts)
    if not text_list:
        return []

    # 按 batch_size 分片
    batches: list[tuple[int, list[str]]] = []
    for i in range(0, len(text_list), batch_size):
        batches.append((i, text_list[i: i + batch_size]))

    # 信号量限制并发数
    sem = asyncio.Semaphore(concurrency)
    results: list[list[float] | None] = [None] * len(text_list)

    async def _worker(start_idx: int, batch: list[str]) -> None:
        # 获取信号量（最多 concurrency 个并发）
        async with sem:
            vectors = await _embed_one_batch(batch)
            for j, vec in enumerate(vectors):
                results[start_idx + j] = vec

    await asyncio.gather(*(_worker(i, b) for i, b in batches))

    # 所有位置都应该被填上
    if any(r is None for r in results):
        raise RuntimeError("embedding 结果有缺失，可能是 API 返回顺序异常")

    return results  # type: ignore[return-value]


# 用户搜索问题时，将问题转为向量
async def embed_query(text: str) -> list[float]:
    """单条 query embedding（语义检索时用）。"""
    vectors = await embed_texts([text])
    return vectors[0]
