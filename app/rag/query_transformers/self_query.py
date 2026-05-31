"""
Self-Query 变换器（Day 25）
=============================

LangChain Self-Query Retriever 的核心思想：
    让 LLM 解析自然语言 query，同时提取：
        1. 语义检索部分（纯语义 query）
        2. 结构化过滤条件（元数据 filter）

例子：
    原始 query：「2024 年后发表的关于 RAG 的论文，用 recursive 策略切块」
    解析结果：
        semantic_query : "RAG 检索增强生成"
        filter_hints   : {"year_gte": 2024, "strategy": "recursive"}

项目中可用的 filter 字段（对应 rag_chunks.metadata）：
    strategy        : chunking 策略（recursive / semantic / parent_child 等）
    level           : chunk 层级（0=leaf / 1=section_summary / 2=doc_summary）
    document_ids    : 限定文档范围（整数列表）
    owner_id        : 文档权限（字符串）

注意：Self-Query 提取的 filter 是「建议」，调用方需要验证后才传给 MetadataFilter。
"""
from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.rag.query_transformers.base import BaseQueryTransformer, TransformResult

logger = logging.getLogger(__name__)

_SELF_QUERY_PROMPT = """\
你是一个结构化查询解析助手。分析以下用户 query，提取：
1. 语义检索部分（用于向量检索）
2. 结构化过滤条件（从 metadata 字段里过滤）

可用的 metadata 字段：
- strategy: chunking 策略（"recursive"/"semantic"/"parent_child"/"hierarchical"/"markdown"/"token"/"late"）
- level: 0=叶子chunk, 1=section摘要, 2=文档摘要
- owner_id: 文档所有者（字符串）

返回 JSON，格式：
{{"semantic_query": "...", "filters": {{...}}}}

示例：
用户 query: "semantic 策略切出来的关于 pgvector 的内容"
返回: {{"semantic_query": "pgvector 向量数据库", "filters": {{"strategy": "semantic"}}}}

用户 query：{query}"""


class SelfQueryTransformer(BaseQueryTransformer):
    """Self-Query：LLM 自动解析 query 并提取过滤条件。

    filter_hints 格式（供调用方更新 MetadataFilter 用）：
        {
            "strategy": "recursive",
            "level": 0,
            "document_ids": [1, 2, 3],
            "owner_id": "alice"
        }
    """

    name = "self_query"
    label = "Self-Query（自动提取过滤条件）"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    async def transform(self, query: str) -> TransformResult:
        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {"role": "user", "content": _SELF_QUERY_PROMPT.format(query=query)},
            ],
            temperature=0.1,   # 低温度确保结构化输出稳定
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()

        semantic_query = query
        filter_hints: dict = {}
        reasoning = raw

        try:
            parsed = json.loads(raw)
            semantic_query = parsed.get("semantic_query", query).strip() or query
            filter_hints = parsed.get("filters", {})
            if not isinstance(filter_hints, dict):
                filter_hints = {}
        except (json.JSONDecodeError, AttributeError) as e:
            logger.warning("[self_query] 解析失败 %s，回退原始 query", e)

        return TransformResult(
            queries=[semantic_query],
            filter_hints=filter_hints,
            reasoning=reasoning,
            transform=self.name,
        )
