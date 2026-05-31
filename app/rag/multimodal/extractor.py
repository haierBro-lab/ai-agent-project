"""
多模态内容提取器（Day 32）
============================

从文档中提取图片，并用 ImageEmbedder 为每张图生成描述和 embedding，
将图片内容纳入 RAG 知识库（与文本 chunk 平行存储）。

流程：
    文档（PDF/DOCX）→ 提取图片字节 → ImageEmbedder → 生成"图片 chunk"
    图片 chunk 的 content = caption（文字描述），embedding = caption 的 embed

与现有 pipeline 集成点：
    在 app/rag/pipeline.py 的 ingest 阶段，text chunk 之后并行处理图片 chunk。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.rag.multimodal.image_embedder import ImageEmbedder, ImageEmbeddingResult

logger = logging.getLogger(__name__)


@dataclass
class ImageChunk:
    """图片提取结果，可直接作为 chunk 插入 DB。"""
    caption: str                 # 图片描述（作为 chunk content）
    embedding: list[float]       # caption 的 embedding
    image_index: int             # 在文档中的图片序号（0-based）
    source_path: str = ""        # 原始图片路径
    meta: dict[str, Any] = field(default_factory=dict)
    tokens_used: int = 0


class MultimodalExtractor:
    """
    从文档提取图片并生成 ImageChunk 列表。

    当前支持：
        - PDF（通过 fitz/PyMuPDF）
        - DOCX（通过 python-docx）
        - 目录下的图片文件（PNG/JPEG/WEBP）
    """

    def __init__(
        self,
        embedder: ImageEmbedder | None = None,
        max_images: int = 20,  # 每文档最多处理图片数（防止超大文档）
        max_concurrency: int = 3,
    ) -> None:
        self._embedder = embedder or ImageEmbedder()
        self._max_images = max_images
        self._max_concurrency = max_concurrency

    async def extract_from_pdf(
        self,
        pdf_bytes: bytes,
        context_hint: str = "",
    ) -> list[ImageChunk]:
        """从 PDF 字节中提取所有图片并生成 ImageChunk。"""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.info("[multimodal] PyMuPDF 不可用，跳过 PDF 图片提取")
            return []

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        image_bytes_list: list[tuple[int, bytes]] = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                base_img = doc.extract_image(xref)
                img_bytes = base_img["image"]
                image_bytes_list.append((len(image_bytes_list), img_bytes))
                if len(image_bytes_list) >= self._max_images:
                    break
            if len(image_bytes_list) >= self._max_images:
                break

        return await self._embed_images(image_bytes_list, context_hint)

    async def extract_from_directory(
        self,
        dir_path: str | Path,
        extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp"),
    ) -> list[ImageChunk]:
        """从目录中扫描图片文件并生成 ImageChunk。"""
        p = Path(dir_path)
        if not p.is_dir():
            logger.warning("[multimodal] 目录不存在: %s", dir_path)
            return []

        image_files = [
            f for f in sorted(p.iterdir())
            if f.suffix.lower() in extensions
        ][: self._max_images]

        pairs = [(i, f.read_bytes()) for i, f in enumerate(image_files)]
        return await self._embed_images(pairs, context_hint="")

    async def _embed_images(
        self,
        image_bytes_list: list[tuple[int, bytes]],
        context_hint: str,
    ) -> list[ImageChunk]:
        """并发 embed 所有图片。"""
        if not image_bytes_list:
            return []

        sem = asyncio.Semaphore(self._max_concurrency)

        async def _embed_one(idx: int, img_bytes: bytes) -> ImageChunk | None:
            async with sem:
                try:
                    result: ImageEmbeddingResult = await self._embedder.embed_image(
                        img_bytes, context_hint, image_path=f"image_{idx}"
                    )
                    return ImageChunk(
                        caption=result.caption,
                        embedding=result.embedding,
                        image_index=idx,
                        source_path=result.image_path,
                        tokens_used=result.tokens_used,
                        meta={"type": "image", "image_index": idx},
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[multimodal] 图片 %d embed 失败: %s", idx, exc)
                    return None

        results = await asyncio.gather(
            *(_embed_one(idx, b) for idx, b in image_bytes_list)
        )
        chunks = [r for r in results if r is not None]
        logger.info("[multimodal] 提取 %d 张图片，成功 %d 张", len(image_bytes_list), len(chunks))
        return chunks
