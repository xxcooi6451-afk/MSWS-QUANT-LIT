"""题材数据质量检查（P0）：缺失不伪装为 0。"""
from __future__ import annotations

from typing import Any


def _asof_norm(v: Any) -> str:
    s = str(v or "").strip().replace("-", "")[:8]
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    s2 = str(v or "").strip()
    return s2[:10] if len(s2) >= 10 else s2


def _source_flags(
    asof: str,
    ladder_asof: str,
    fund_asof: str,
    fund_ready: bool | None,
    missing: list[str],
    stale: list[str],
    warnings: list[str],
) -> None:
    if asof and ladder_asof and asof != ladder_asof:
        stale.append("ladder_asof_mismatch")
        warnings.append(f"天梯 asof={ladder_asof} ≠ 基准 asof={asof}")
    if asof and fund_asof and asof != fund_asof:
        stale.append("fund_asof_mismatch")
        warnings.append(f"资金 asof={fund_asof} ≠ 基准 asof={asof}")
        if "fund_snapshot_same_day" not in missing:
            missing.append("fund_snapshot_same_day")
    if fund_ready is False:
        if "fund_snapshot" not in missing:
            missing.append("fund_snapshot")
        warnings.append("资金快照缺失或未就绪；资金维不记零")


def _fill_ratio_warning(
    ratio: float | None, missing: list[str], warnings: list[str]
) -> None:
    if ratio is None:
        return
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return
    if value < 0.5:
        warnings.append(f"天梯题材标签覆盖率偏低 ({value:.0%})")
        if "ladder_theme_labels" not in missing:
            missing.append("ladder_theme_labels")


def _quality_status(asof: str, missing: list[str], stale: list[str]) -> str:
    if not asof:
        return "FAIL"
    if "fund_snapshot" in missing or stale or missing:
        return "WARN"
    return "PASS"


def _coverage_ratio(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def assess_theme_data_quality(
    *,
    asof: str | None = None,
    ladder_asof: str | None = None,
    fund_asof: str | None = None,
    ladder_theme_fill_ratio: float | None = None,
    fund_ready: bool | None = None,
    missing_fields: list[str] | None = None,
    source_conflicts: list[str] | None = None,
) -> dict[str, Any]:
    """输出 quality 壳；资金缺失 → WARN，不填零。"""
    missing = list(missing_fields or [])
    stale: list[str] = []
    conflicts = list(source_conflicts or [])
    warnings: list[str] = []

    a = _asof_norm(asof)
    la = _asof_norm(ladder_asof)
    fa = _asof_norm(fund_asof)

    _source_flags(a, la, fa, fund_ready, missing, stale, warnings)
    _fill_ratio_warning(ladder_theme_fill_ratio, missing, warnings)

    if not a:
        missing.append("asof")
    status = _quality_status(a, missing, stale)

    coverage = _coverage_ratio(ladder_theme_fill_ratio)

    return {
        "status": status,
        "missing_fields": missing,
        "stale_sources": stale,
        "coverage_ratio": coverage,
        "source_conflicts": conflicts,
        "confidence": (
            0.9
            if status == "PASS"
            else (0.55 if status == "WARN" else 0.2)
        ),
        "asof": a or None,
        "ladder_asof": la or None,
        "fund_asof": fa or None,
        "warnings": warnings,
        "note": "缺失字段不伪装为数值 0",
    }
