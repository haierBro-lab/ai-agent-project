"""
Streaming Citation Engine（Day 30）
=====================================

功能：在 LLM 生成答案的过程中，把引用来源内联标注到文本里。

输出格式示例：
    "RAG 全称检索增强生成[1]，由 Lewis et al. 2020 提出[2]。"

设计思路：
    1. 把压缩后的 chunk 编号（[1][2][3]...）拼入 system prompt
    2. 要求 LLM 用 [数字] 格式内联引用
    3. 流式输出时直接透传 token（引用标记由 LLM 自然插入）
    4. 生成完毕后，解析正文中出现的 [N] 提取实际被引用的 chunk_id

CitedChunk（可导出）：被引用的 chunk 摘要，含 chunk_id / source_url / snippet。
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Any

logger = logging.getLogger(__name__)


@dataclass
class CitedChunk:
    """单个被引用的文献片段。"""

    ref_number: int          # 出现在正文中的引用编号（1-based）
    chunk_id: int            # 对应 DB 中的 chunk_id（-N 表示外部 web chunk）
    snippet: str             # chunk 内容摘要（前 200 字）
    source_url: str = ""     # 可选：原始 URL（来自 meta["url"]）
    document_id: int = -1    # 对应文档 ID


def _build_context_block(chunks: list[Any]) -> tuple[str, dict[int, Any]]:
    """
    把 chunk 列表转换为带编号的上下文文本块。

    返回：
        context_text  : 供 system prompt 使用的文本
        ref_map       : {编号(1-based): chunk}
    """
    lines: list[str] = []
    ref_map: dict[int, Any] = {}
    for i, chunk in enumerate(chunks, start=1):
        content = getattr(chunk, "content", str(chunk))
        lines.append(f"[{i}] {content[:800]}")  # 每个 chunk 最多 800 字
        ref_map[i] = chunk
    return "\n\n".join(lines), ref_map


def _extract_citation_numbers(text: str) -> list[int]:
    """从生成文本中提取所有 [N] 形式的引用编号（去重、排序）。"""
    raw = re.findall(r"\[(\d+)\]", text)
    seen: set[int] = set()
    result: list[int] = []
    for s in raw:
        n = int(s)
        if n not in seen:
            seen.add(n)
            result.append(n)
    return result


class CitationEngine:
    """引用引擎：构建带引用的 system prompt，并解析生成结果中的引用。"""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    def build_system_prompt(self, context_text: str) -> str:
        """生成包含引用规范的 system prompt。"""
        return (
            "你是一个精确的问答助手。\n"
            "回答时必须用 [数字] 格式内联引用来源，例如：「RAG 是检索增强生成[1]。」\n"
            "只引用下方提供的文献，不要编造来源。\n\n"
            "=== 参考文献 ===\n"
            f"{context_text}\n"
            "=== 文献结束 ==="
        )

    async def generate_with_citations(
        self,
        query: str,
        chunks: list[Any],
    ) -> tuple[str, list[CitedChunk]]:
        """
        非流式生成带引用的答案。

        Returns:
            (answer_text, cited_chunks)
        """
        context_text, ref_map = _build_context_block(chunks)
        system_prompt = self.build_system_prompt(context_text)

        resp = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.3,
        )
        answer = resp.choices[0].message.content.strip()
        cited = self._resolve_citations(answer, ref_map)
        return answer, cited

    async def stream_with_citations(
        self,
        query: str,
        chunks: list[Any],
    ) -> AsyncIterator[str]:
        """
        流式生成带引用的答案（yield token）。

        调用方负责拼接完整文本后再调用 resolve_citations()。
        """
        context_text, _ = _build_context_block(chunks)
        system_prompt = self.build_system_prompt(context_text)

        stream = await self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.3,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def resolve_citations(
        self,
        answer_text: str,
        chunks: list[Any],
    ) -> list[CitedChunk]:
        """从已生成的文本中提取被引用的 chunk 信息。"""
        _, ref_map = _build_context_block(chunks)
        return self._resolve_citations(answer_text, ref_map)

    def _resolve_citations(
        self,
        answer_text: str,
        ref_map: dict[int, Any],
    ) -> list[CitedChunk]:
        """内部实现：解析引用编号并构建 CitedChunk 列表。"""
        numbers = _extract_citation_numbers(answer_text)
        cited: list[CitedChunk] = []
        for n in numbers:
            chunk = ref_map.get(n)
            if chunk is None:
                continue  # LLM 幻觉出了不存在的引用编号
            content = getattr(chunk, "content", "")
            meta = getattr(chunk, "meta", {}) or {}
            cited.append(
                CitedChunk(
                    ref_number=n,
                    chunk_id=getattr(chunk, "chunk_id", -1),
                    snippet=content[:200],
                    source_url=meta.get("url", ""),
                    document_id=getattr(chunk, "document_id", -1),
                )
            )
        return cited
