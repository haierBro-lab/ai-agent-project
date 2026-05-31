"""
Day 32：RAG 安全层测试
=======================

覆盖：PIIFilter（正则降级）/ AccessController
不测试 Presidio 真实加载（需要 spaCy 模型），只测正则路径。
"""
from __future__ import annotations

import pytest


# ─── PIIFilter ────────────────────────────────────────────────────────────────

class TestPIIFilter:

    def _make_filter(self) -> "PIIFilter":
        from app.rag.security.pii_filter import PIIFilter
        f = PIIFilter(fallback_to_regex=True)
        f._presidio_available = False  # 强制正则路径
        return f

    def test_email_detected_and_replaced(self):
        """邮箱应被检测并替换。"""
        f = self._make_filter()
        result = f.filter("联系我：user@example.com，谢谢")
        assert "EMAIL_ADDRESS" in result.detected_types
        assert "user@example.com" not in result.anonymized_text
        assert "<EMAIL_ADDRESS>" in result.anonymized_text

    def test_phone_detected_and_replaced(self):
        """中国手机号应被检测并替换。"""
        f = self._make_filter()
        result = f.filter("我的手机号是 13812345678，请联系")
        assert "PHONE_NUMBER" in result.detected_types
        assert "13812345678" not in result.anonymized_text

    def test_id_card_detected(self):
        """身份证号应被检测。"""
        f = self._make_filter()
        result = f.filter("身份证：110101199003071234")
        assert "ID_CARD_NUMBER" in result.detected_types

    def test_ip_address_detected(self):
        """IP 地址应被检测。"""
        f = self._make_filter()
        result = f.filter("服务器 IP：192.168.1.100")
        assert "IP_ADDRESS" in result.detected_types
        assert "192.168.1.100" not in result.anonymized_text

    def test_no_pii_text_passes_through(self):
        """无 PII 文本原样返回，has_pii=False。"""
        f = self._make_filter()
        result = f.filter("这是一段普通的文字，没有个人信息。")
        assert result.has_pii is False
        assert result.anonymized_text == "这是一段普通的文字，没有个人信息。"
        assert result.detected_types == []

    def test_empty_text(self):
        """空文本直接返回，不崩溃。"""
        f = self._make_filter()
        result = f.filter("")
        assert result.has_pii is False

    def test_multiple_pii_types(self):
        """同一文本中多种 PII 都被检测到。"""
        f = self._make_filter()
        result = f.filter("邮箱：test@foo.com，电话：13900001234")
        assert "EMAIL_ADDRESS" in result.detected_types
        assert "PHONE_NUMBER" in result.detected_types

    def test_filter_batch(self):
        """批量过滤返回与输入数量相同的结果列表。"""
        f = self._make_filter()
        texts = ["hello@test.com", "普通文字", "手机 13811112222"]
        results = f.filter_batch(texts)
        assert len(results) == 3
        assert results[0].has_pii is True
        assert results[1].has_pii is False
        assert results[2].has_pii is True


# ─── AccessController ─────────────────────────────────────────────────────────

class TestAccessController:

    def _make_controller(self):
        from app.rag.security.access_control import AccessController
        return AccessController()

    def test_admin_sees_all_documents(self):
        """admin 角色可访问任何文档。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        admin = UserContext(user_id="admin1", role="admin")
        doc = {"owner_id": "other_user"}

        assert ctrl.check_document_access(admin, doc) is True

    def test_user_sees_own_documents(self):
        """普通用户可访问自己的文档。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        user = UserContext(user_id="alice", role="user")
        doc = {"owner_id": "alice"}

        assert ctrl.check_document_access(user, doc) is True

    def test_user_sees_public_documents(self):
        """owner_id=None 的文档视为 public，所有用户可访问。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        user = UserContext(user_id="alice", role="user")
        doc = {"owner_id": None}

        assert ctrl.check_document_access(user, doc) is True

    def test_user_cannot_see_others_documents(self):
        """普通用户不能访问他人私有文档。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        user = UserContext(user_id="alice", role="user")
        doc = {"owner_id": "bob"}

        assert ctrl.check_document_access(user, doc) is False

    def test_require_access_raises_on_denied(self):
        """无权访问时 require_access 应抛出 AccessControlError。"""
        from app.rag.security.access_control import UserContext, AccessControlError

        ctrl = self._make_controller()
        user = UserContext(user_id="alice", role="user")
        doc = {"owner_id": "bob"}

        with pytest.raises(AccessControlError):
            ctrl.require_access(user, doc, "doc_123")

    def test_build_filter_for_user_injects_owner_id(self):
        """普通用户的过滤器应注入 owner_id。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        user = UserContext(user_id="alice", role="user")
        f = ctrl.build_filter(user)

        assert f.owner_id == "alice"

    def test_build_filter_for_admin_no_owner_id(self):
        """admin 的过滤器不注入 owner_id（可见所有文档）。"""
        from app.rag.security.access_control import UserContext

        ctrl = self._make_controller()
        admin = UserContext(user_id="admin1", role="admin")
        f = ctrl.build_filter(admin)

        assert f.owner_id is None
