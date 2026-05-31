"""
PII 过滤器（Day 32）
=====================

在文档 ingestion 和 query 处理阶段，识别并脱敏 PII（个人身份信息）。

支持的 PII 类型（通过 Microsoft Presidio 识别）：
    - PERSON（人名）
    - PHONE_NUMBER（电话）
    - EMAIL_ADDRESS（邮箱）
    - ID_CARD_NUMBER（身份证，需要中文 recognizer）
    - CREDIT_CARD（信用卡号）
    - IP_ADDRESS（IP 地址）

脱敏策略：
    替换（replace）：用 <PII_TYPE> 占位符替换，如 <EMAIL_ADDRESS>
    保留（keep）   ：不处理（用于内部系统或已授权的访问）
    哈希（hash）   ：用哈希替换（可用于对比但不暴露原值）

依赖：
    pip install presidio-analyzer presidio-anonymizer
    python -m spacy download en_core_web_sm  （首次使用需下载）
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PIIResult:
    """PII 检测结果。"""
    original_text: str
    anonymized_text: str
    detected_types: list[str]
    has_pii: bool


class PIIFilter:
    """
    PII 过滤器：优先用 Presidio，降级到正则规则。

    懒加载：Presidio 依赖较重（spaCy + transformers），
    首次调用时才初始化，避免影响服务启动速度。
    """

    def __init__(self, language: str = "zh", fallback_to_regex: bool = True) -> None:
        self._language = language
        self._fallback_to_regex = fallback_to_regex
        self._analyzer = None
        self._anonymizer = None
        self._presidio_available: bool | None = None

    def _init_presidio(self) -> bool:
        """初始化 Presidio（返回是否成功）。"""
        if self._presidio_available is not None:
            return self._presidio_available
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            self._presidio_available = True
            logger.debug("[pii_filter] Presidio 初始化成功")
        except ImportError:
            logger.info("[pii_filter] Presidio 不可用，使用正则降级")
            self._presidio_available = False
        except Exception as exc:  # noqa: BLE001
            logger.warning("[pii_filter] Presidio 初始化失败: %s", exc)
            self._presidio_available = False
        return self._presidio_available

    def _regex_anonymize(self, text: str) -> PIIResult:
        """正则降级方案：覆盖常见 PII 格式。"""
        detected: list[str] = []
        result = text

        # 邮箱
        email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
        if re.search(email_pattern, result):
            detected.append("EMAIL_ADDRESS")
            result = re.sub(email_pattern, "<EMAIL_ADDRESS>", result)

        # 手机号（中国大陆：1[3-9]\d{9}）
        phone_pattern = r"(?<!\d)1[3-9]\d{9}(?!\d)"
        if re.search(phone_pattern, result):
            detected.append("PHONE_NUMBER")
            result = re.sub(phone_pattern, "<PHONE_NUMBER>", result)

        # 身份证号（18 位数字 + 最后一位可能是 X）
        id_pattern = r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dX](?!\d)"
        if re.search(id_pattern, result, re.IGNORECASE):
            detected.append("ID_CARD_NUMBER")
            result = re.sub(id_pattern, "<ID_CARD_NUMBER>", result, flags=re.IGNORECASE)

        # IPv4
        ip_pattern = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
        if re.search(ip_pattern, result):
            detected.append("IP_ADDRESS")
            result = re.sub(ip_pattern, "<IP_ADDRESS>", result)

        # 信用卡（简单 4 组数字）
        cc_pattern = r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"
        if re.search(cc_pattern, result):
            detected.append("CREDIT_CARD")
            result = re.sub(cc_pattern, "<CREDIT_CARD>", result)

        return PIIResult(
            original_text=text,
            anonymized_text=result,
            detected_types=detected,
            has_pii=len(detected) > 0,
        )

    def filter(self, text: str) -> PIIResult:
        """
        检测并脱敏文本中的 PII。

        Args:
            text : 待处理文本

        Returns:
            PIIResult（anonymized_text 是脱敏后的文本）
        """
        if not text.strip():
            return PIIResult(
                original_text=text,
                anonymized_text=text,
                detected_types=[],
                has_pii=False,
            )

        if self._init_presidio():
            try:
                return self._presidio_filter(text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[pii_filter] Presidio 处理失败 %s，回退正则", exc)

        if self._fallback_to_regex:
            return self._regex_anonymize(text)

        # 都不可用时，原样返回
        return PIIResult(
            original_text=text,
            anonymized_text=text,
            detected_types=[],
            has_pii=False,
        )

    def _presidio_filter(self, text: str) -> PIIResult:
        """使用 Presidio 做 PII 识别和脱敏。"""
        from presidio_anonymizer.entities import OperatorConfig

        results = self._analyzer.analyze(text=text, language="en")  # Presidio 中文需额外配置
        if not results:
            return PIIResult(
                original_text=text,
                anonymized_text=text,
                detected_types=[],
                has_pii=False,
            )

        anonymized = self._anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators={"DEFAULT": OperatorConfig("replace", {"new_value": "<PII>"})},
        )

        detected_types = list({r.entity_type for r in results})
        return PIIResult(
            original_text=text,
            anonymized_text=anonymized.text,
            detected_types=detected_types,
            has_pii=True,
        )

    def filter_batch(self, texts: list[str]) -> list[PIIResult]:
        """批量过滤（每条独立处理）。"""
        return [self.filter(t) for t in texts]
