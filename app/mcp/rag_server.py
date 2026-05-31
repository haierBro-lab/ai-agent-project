"""
RAG MCP Server（本地知识库检索）
==================================

职责：
    把「项目自身的学习笔记」做成可检索的知识库，让 Research Agent 写内容前
    能先回忆「我们自己学过什么」—— 吃自己的狗粮（dogfooding）。

知识库来源：
    agent-learning/day*/README.md + phase1-review.md
    （Day 01-13 每天的学习笔记，共 10+ 篇）

核心流程：
    1. 启动时扫描所有 README.md
    2. 按 Markdown H2/H3 切块（每块一般 200-800 字）
    3. 调用 OpenAI embedding API 生成向量（text-embedding-3-small）
    4. 向量缓存到 data/rag_embeddings.json（按内容 hash 去重，启动秒级）
    5. 查询时：embed query → cosine similarity → top-k

设计取舍：
    - 不引入 Chroma/FAISS/LanceDB：依赖收敛，纯 Python cosine 对小库足够
    - 不引入 LangChain 的 text splitter：Markdown 结构天然可切，手写更可控
    - 缓存按 sha256(content) 作为 key，README 修改后会自动重算受影响块
rag
启动方式：
    python -m app.mcp.rag_server
"""
from __future__ import annotations

import os
import re
import sys
import json
import math
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Iterable

from pydantic import Field
from mcp.server.fastmcp import FastMCP

# Windows GBK 兼容
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from openai import OpenAI
from app.config import OPENAI_API_KEY, OPENAI_BASE_URL

# --------------- 路径约定 ---------------
# .../ai-agent-project/app/mcp/rag_server.py
# parents[3] = .../agent-learning/
_AGENT_LEARNING_ROOT = Path(__file__).resolve().parents[3]
_PROJECT_ROOT = Path(__file__).resolve().parents[2]          # .../ai-agent-project/

# parents=True，递归创建所有父目录，data/ 不存在时自动创建
# exist_ok=True，目录已存在不报错，第二次启动时跳过创建
_CACHE_PATH = _PROJECT_ROOT / "data" / "rag_embeddings.json"
_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "text-embedding-3-small"    # 1536 维，便宜且效果好


# --------------- Chunk 数据结构 ---------------
@dataclass
class Chunk:
    """一个可检索块：H2/H3 标题 + 正文 + 向量"""
    chunk_id: str              # hash(content)，缓存 key
    source: str                # 相对路径，例：day05-langgraph-core/README.md
    section: str               # 标题路径，例：## 核心知识点 > ### 1. StateGraph
    content: str               # 正文 + 标题拼接
    embedding: list[float]     # OpenAI embedding 向量

    # 将 Chunk 转换为字典，便于 JSON 序列化。
    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Chunk":
        return cls(**d)


# --------------- Markdown 切块 ---------------
# ^(#{1,6})：捕获行首的 1-6 个 #（标题层级）
# \s+：至少一个空格
# (.+?)：捕获标题内容（非贪婪模式）
# \s*$：忽略行尾空白
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _split_markdown(md: str, source: str) -> Iterable[tuple[str, str]]:
    """
    按 H2/H3 切块，返回 (section_path, content) 迭代器。
    H1 作为文档级别标题，每个 block 都带上；H2/H3 作为切块边界。

    为什么不切到 H4+？颗粒度太细会丢上下文；H2/H3 是笔记里的自然段落单位。
    """
    lines = md.split("\n")
    doc_title = ""
    current_h2 = ""
    current_h3 = ""
    buffer: list[str] = []

    # 这是整个函数的核心逻辑，负责将一个完整的 Chunk 打包输出。
    def flush() -> tuple[str, str] | None:
        if not buffer:
            return None
        section_parts = [p for p in [doc_title, current_h2, current_h3] if p]
        # 将过滤后的标题列表用 " > " 连接成面包屑路径；如果所有标题都为空，则用文件名作为兜底。
        section = " > ".join(section_parts) if section_parts else source
        # 将累积在 buffer 中的各行文本合并成一个完整字符串，并去除首尾空白。
        content = "\n".join(buffer).strip()
        buffer.clear()
        if len(content) < 40:    # 过短块过滤（空章节/只有标题）
            return None
        # 正文前带上 section，让 embedding 能 capture 主题
        return section, f"{section}\n\n{content}"

    chunks: list[tuple[str, str]] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if not m:
            buffer.append(line)
            continue
        level = len(m.group(1))
        title = m.group(2).strip()
        if level == 1:
            doc_title = title
        elif level == 2:
            c = flush()
            if c:
                chunks.append(c)
            current_h2 = title
            current_h3 = ""
        elif level == 3:
            c = flush()
            if c:
                chunks.append(c)
            current_h3 = title
        else:
            buffer.append(line)

    c = flush()
    if c:
        chunks.append(c)

    yield from chunks


# --------------- 知识库构建（懒加载 + 缓存） ---------------
_knowledge_base: list[Chunk] = []
# 初始状态是关闭的（False），表示知识库还没加载。
_loaded: bool = False


def _load_cache() -> dict[str, Chunk]:
    if not _CACHE_PATH.exists():
        return {}
    try:
        raw = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        return {c["chunk_id"]: Chunk.from_json(c) for c in raw}
    except Exception as e:
        print(f"[rag] 缓存读取失败，忽略：{e}", file=sys.stderr)
        return {}


def _save_cache(chunks: list[Chunk]) -> None:
    _CACHE_PATH.write_text(
        json.dumps([c.to_json() for c in chunks], ensure_ascii=False),
        encoding="utf-8",
    )


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """批量调 OpenAI embedding，单次最多 2048 条（官方限制）"""
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def _ensure_loaded() -> None:
    """首次查询前构建知识库；增量识别新/改动的块，只对这些块调 embedding"""
    global _loaded, _knowledge_base
    # 如果已经加载过了，直接返回，什么都不做
    if _loaded:
        return

    cache = _load_cache()
    all_chunks: list[Chunk] = []
    pending: list[tuple[int, str, str, str]] = []   # (placeholder_idx, chunk_id, section, content)

    # 扫描所有 README.md + phase1-review.md
    md_files = sorted(_AGENT_LEARNING_ROOT.glob("**/README.md"))
    extras = [_AGENT_LEARNING_ROOT / "phase1-review.md"]
    md_files += [p for p in extras if p.exists()]

    for md_path in md_files:
        # 跳过项目自己的 README（避免递归 ingest）
        try:
            rel = md_path.relative_to(_AGENT_LEARNING_ROOT)
        except ValueError:
            continue
        if "ai-agent-project" in rel.parts:
            continue

        text = md_path.read_text(encoding="utf-8", errors="replace")
        source = str(rel).replace("\\", "/")

        for section, content in _split_markdown(text, source):
            chunk_id = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            if chunk_id in cache:
                all_chunks.append(cache[chunk_id])
            else:
                # 占位，embedding 稍后统一批量生成
                placeholder = Chunk(chunk_id=chunk_id, source=source, section=section, content=content, embedding=[])
                all_chunks.append(placeholder)
                pending.append((len(all_chunks) - 1, chunk_id, section, content))

    # 批量 embedding 新增块
    if pending:
        print(f"[rag] 增量 embedding {len(pending)} 个新块...", file=sys.stderr)
        batch_texts = [p[3] for p in pending]
        # OpenAI 单次 input 最大 8192 tokens / 2048 条，保守按 64 条一批
        batch_size = 64
        for i in range(0, len(batch_texts), batch_size):
            sub = batch_texts[i : i + batch_size]
            vecs = _embed_batch(sub)
            for j, vec in enumerate(vecs):
                idx, cid, section, content = pending[i + j]
                all_chunks[idx] = Chunk(chunk_id=cid, source=all_chunks[idx].source, section=section, content=content, embedding=vec)
        _save_cache(all_chunks)
    else:
        print(f"[rag] 缓存命中，加载 {len(all_chunks)} 个块（0 次 embedding 调用）", file=sys.stderr)

    _knowledge_base = all_chunks
    _loaded = True
    print(f"[rag] 知识库就绪：{len(_knowledge_base)} 个块，来自 {len(md_files)} 个文件", file=sys.stderr)


# --------------- 相似度 ---------------
def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# --------------- MCP Server ---------------
mcp = FastMCP("rag-server")


@mcp.tool()
def knowledge_search(
    query: str = Field(description="自然语言查询，如『LangGraph 的 Checkpoint 怎么实现？』"),
    top_k: int = Field(default=5, description="返回 top-k 块，1-10"),
) -> str:
    """
    检索项目学习笔记知识库，返回最相关的段落。
    覆盖范围：Day 01-13 所有 README + Phase 1 总结。
    典型用途：Research Agent 写内容前回忆「我们学过的技术栈细节」。
    """
    try:
        _ensure_loaded()
        if not _knowledge_base:
            return "知识库为空，检查 agent-learning/ 目录下是否有 README.md"

        query_vec = _embed_batch([query])[0]
        scored = [(_cosine(query_vec, c.embedding), c) for c in _knowledge_base]
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[: max(1, min(top_k, 10))]

        parts = [f"查询：{query}\n共检索 {len(_knowledge_base)} 块，返回 Top {len(top)}\n"]
        for i, (score, chunk) in enumerate(top, 1):
            parts.append(
                f"[{i}] 相似度 {score:.3f}\n"
                f"    来源：{chunk.source}\n"
                f"    章节：{chunk.section}\n"
                f"    内容：{chunk.content[:400]}\n"
            )
        return "\n".join(parts)

    except Exception as e:
        return f"知识库检索失败：{type(e).__name__}: {e}"


@mcp.tool()
def list_sources() -> str:
    """列出知识库覆盖的所有源文件，便于调试"""
    _ensure_loaded()
    sources = sorted({c.source for c in _knowledge_base})
    counts = {s: sum(1 for c in _knowledge_base if c.source == s) for s in sources}
    lines = [f"共 {len(sources)} 个源文件，{len(_knowledge_base)} 个块\n"]
    for s in sources:
        lines.append(f"  - {s}  ({counts[s]} 块)")
    return "\n".join(lines)


@mcp.resource("rag://stats")
def stats() -> str:
    _ensure_loaded()
    return json.dumps(
        {
            "total_chunks": len(_knowledge_base),
            "sources": len({c.source for c in _knowledge_base}),
            "embedding_model": EMBEDDING_MODEL,
            "cache_path": str(_CACHE_PATH),
        },
        ensure_ascii=False,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
