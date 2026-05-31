"""
图像嵌入器（Day 32）
=====================

功能：将图片转换为可检索的文本描述，纳入 RAG 知识库。

两种策略：
    1. VLM Caption（默认）：用 GPT-4o Vision 生成图片描述文本，再对描述文本做 embedding
       - 优点：语义理解好，描述自然语言
       - 缺点：需要调 OpenAI Vision API（有成本）

    2. CLIP 直接向量化（可选扩展，本项目预留接口）：
       - 优点：无需 LLM，速度快
       - 缺点：跨模态检索精度不如 VLM 描述

本项目实现策略 1（VLM Caption + Text Embedding），符合主流生产实践。

依赖：
    pip install Pillow              # 图片处理
    openai                          # Vision API（已有）

不依赖 CLIP（减少重型 ML 依赖，CLIP 模型 ~1.5GB）。
"""
from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ImageEmbeddingResult:
    """图像嵌入结果。"""
    caption: str           # VLM 生成的描述
    embedding: list[float]  # caption 的文本 embedding
    image_path: str = ""   # 原始图片路径（供调试）
    tokens_used: int = 0   # Vision API token 消耗


class ImageEmbedder:
    """
    图像嵌入器：图片 → VLM Caption → Text Embedding。

    主要用于处理文档中嵌入的图片（图表、截图、流程图）。
    """

    def __init__(
        self,
        caption_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        max_image_size: int = 1024,  # 长边最大像素（超出则缩放）
    ) -> None:
        self._caption_model = caption_model
        self._embed_model = embed_model
        self._max_size = max_image_size
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
            self._client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        return self._client

    def _resize_image(self, image_bytes: bytes) -> bytes:
        """如果图片过大，按长边缩放（减少 Vision API token 消耗）。"""
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(image_bytes))
            w, h = img.size
            long_side = max(w, h)

            if long_side <= self._max_size:
                return image_bytes

            scale = self._max_size / long_side
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)

            buf = io.BytesIO()
            fmt = img.format or "PNG"
            img.save(buf, format=fmt)
            return buf.getvalue()
        except ImportError:
            logger.debug("[image_embed] Pillow 不可用，跳过缩放")
            return image_bytes
        except Exception as exc:  # noqa: BLE001
            logger.warning("[image_embed] 图片缩放失败: %s", exc)
            return image_bytes

    def _to_base64_url(self, image_bytes: bytes, mime: str = "image/png") -> str:
        """转换为 base64 data URL（OpenAI Vision API 格式）。"""
        b64 = base64.b64encode(image_bytes).decode()
        return f"data:{mime}:{b64}"

    async def generate_caption(
        self,
        image_bytes: bytes,
        context_hint: str = "",
    ) -> tuple[str, int]:
        """
        用 VLM 生成图片描述。

        Args:
            image_bytes  : 图片字节（PNG/JPEG/WEBP）
            context_hint : 可选的上下文提示（如「这是一张系统架构图」）

        Returns:
            (caption_text, tokens_used)
        """
        resized = self._resize_image(image_bytes)
        img_url = self._to_base64_url(resized)

        prompt = "请详细描述这张图片的内容，重点关注文字、数据、结构和关键信息。"
        if context_hint:
            prompt = f"{context_hint}\n{prompt}"

        resp = await self._get_client().chat.completions.create(
            model=self._caption_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": img_url}},
                    ],
                }
            ],
            max_tokens=500,
        )
        caption = resp.choices[0].message.content.strip()
        tokens = resp.usage.total_tokens if resp.usage else 0
        return caption, tokens

    async def embed_text(self, text: str) -> list[float]:
        """对文本做 embedding（复用现有 embed 基础设施）。"""
        resp = await self._get_client().embeddings.create(
            model=self._embed_model,
            input=text,
        )
        return resp.data[0].embedding

    async def embed_image(
        self,
        image_bytes: bytes,
        context_hint: str = "",
        image_path: str = "",
    ) -> ImageEmbeddingResult:
        """
        完整流程：图片 → Caption → Embedding。

        Args:
            image_bytes  : 图片字节
            context_hint : 可选上下文提示
            image_path   : 图片来源路径（用于溯源，不影响计算）

        Returns:
            ImageEmbeddingResult
        """
        # Step 1：生成描述
        caption, tokens = await self.generate_caption(image_bytes, context_hint)
        logger.debug("[image_embed] 生成描述 %d tokens: %s...", tokens, caption[:50])

        # Step 2：对描述文本做 embedding
        embedding = await self.embed_text(caption)

        return ImageEmbeddingResult(
            caption=caption,
            embedding=embedding,
            image_path=image_path,
            tokens_used=tokens,
        )

    async def embed_image_from_file(
        self,
        path: str | Path,
        context_hint: str = "",
    ) -> ImageEmbeddingResult:
        """从文件路径读取并 embed 图片。"""
        p = Path(path)
        image_bytes = p.read_bytes()
        return await self.embed_image(image_bytes, context_hint, str(p))
