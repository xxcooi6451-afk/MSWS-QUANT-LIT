"""数据质量结果工具（C4-1：warnings 只追加，禁止空列表覆盖）。"""
from __future__ import annotations

from typing import Any


def append_warnings(
    data_quality: dict[str, Any] | None,
    *messages: str | None,
) -> dict[str, Any]:
    """向 data_quality.warnings 追加非空消息；永不替换为 []。"""
    dq = dict(data_quality or {})
    existing = list(dq.get("warnings") or [])
    for msg in messages:
        text = str(msg or "").strip()
        if text and text not in existing:
            existing.append(text)
    dq["warnings"] = existing
    return dq


def merge_warning_lists(
    primary: list[str] | None,
    *extras: list[str] | None,
) -> list[str]:
    """合并多路警告，保序去重。"""
    out: list[str] = []
    for bucket in (primary, *extras):
        for msg in bucket or []:
            text = str(msg or "").strip()
            if text and text not in out:
                out.append(text)
    return out


def ensure_data_quality(
    raw: dict[str, Any] | None,
    *,
    default_status: str = "PASS",
) -> dict[str, Any]:
    """规范化 DataQualityResult；若误传 warnings=[] 也不丢既有键外的状态。"""
    dq = dict(raw or {})
    status = str(dq.get("status") or default_status)
    warnings = list(dq.get("warnings") or [])
    # 显式拒绝「用空列表抹掉」语义：调用方若想清空必须走专用 API（本模块不提供）
    return {
        **dq,
        "status": status,
        "warnings": warnings,
    }
