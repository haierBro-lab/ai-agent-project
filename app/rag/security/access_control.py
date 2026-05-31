"""
文档级访问控制（Day 32）
=========================

目标：确保用户只能检索到自己有权限访问的文档。

设计思路：
    - 每个文档（RagDocument）有 owner_id + visibility 字段
    - 检索时注入访问过滤器（MetadataFilter.owner_id）
    - 管理员可访问所有文档（role="admin"）
    - 普通用户只能访问 public 文档 + 自己的文档

访问控制模型（简化 RBAC）：
    visibility:
        public  → 所有用户可访问
        private → 仅 owner 可访问
        team    → 同 team_id 的用户可访问（需扩展 team 字段，Day 33 后）

与 RAG 管道的集成：
    在 MetadataFilter 中注入 owner_id，Dense/BM25/Hybrid
    检索器已在 SQL WHERE 子句中过滤。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.rag.retrievers.base import MetadataFilter

logger = logging.getLogger(__name__)


@dataclass
class UserContext:
    """调用方的身份信息（从 JWT 或 session 提取）。"""
    user_id: str
    role: str = "user"        # "user" / "admin" / "readonly"
    team_id: str | None = None


class AccessControlError(Exception):
    """访问被拒绝。"""


class AccessController:
    """
    访问控制器：根据 UserContext 限定可检索的文档范围。

    与检索器的集成点：
        filter = controller.build_filter(user_ctx, base_filter)
        results = await retriever.retrieve(query, filters=filter)
    """

    def build_filter(
        self,
        user_ctx: UserContext,
        base_filter: MetadataFilter | None = None,
    ) -> MetadataFilter:
        """
        根据用户身份构建访问过滤器。

        Admin → 不注入 owner_id（可见所有文档）
        User  → 注入 owner_id=user_id（只见自己的 + public 文档）

        Args:
            user_ctx    : 用户身份
            base_filter : 上游传入的基础过滤条件（level/strategy/document_ids）

        Returns:
            注入了访问控制的 MetadataFilter
        """
        if base_filter is None:
            base_filter = MetadataFilter()

        # Admin 不限制
        if user_ctx.role == "admin":
            logger.debug("[access_ctrl] admin 用户 %s，不注入 owner_id", user_ctx.user_id)
            return base_filter

        # 普通用户注入 owner_id
        # 检索器的 SQL 过滤：WHERE owner_id = :owner_id OR owner_id IS NULL（public 文档）
        # 注：owner_id IS NULL 视为 public，这是 Day 22 ingest 时的约定
        extra = dict(base_filter.extra or {})
        extra["_access_user_id"] = user_ctx.user_id

        return MetadataFilter(
            level=base_filter.level,
            strategy=base_filter.strategy,
            owner_id=user_ctx.user_id,  # 触发 SQL owner_id 过滤
            document_ids=base_filter.document_ids,
            extra=extra,
        )

    def check_document_access(
        self,
        user_ctx: UserContext,
        document: Any,  # RagDocument 或 dict
    ) -> bool:
        """
        检查用户是否可访问指定文档。

        返回 True = 允许，False = 拒绝
        """
        if user_ctx.role == "admin":
            return True

        doc_owner = (
            document.get("owner_id") if isinstance(document, dict)
            else getattr(document, "owner_id", None)
        )

        # owner_id 为 None → public 文档，所有用户可访问
        if doc_owner is None:
            return True

        # owner_id 匹配 → 文档所有者
        if doc_owner == user_ctx.user_id:
            return True

        # TODO：team 访问（Day 33 扩展）

        return False

    def require_access(
        self,
        user_ctx: UserContext,
        document: Any,
        resource_name: str = "document",
    ) -> None:
        """
        检查访问权限，无权限时抛出 AccessControlError。
        """
        if not self.check_document_access(user_ctx, document):
            logger.warning(
                "[access_ctrl] 用户 %s 无权访问 %s", user_ctx.user_id, resource_name
            )
            raise AccessControlError(
                f"用户 {user_ctx.user_id} 无权访问 {resource_name}"
            )
