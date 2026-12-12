"""指标字典 Schema 校验（C3-3）。

缺 R0 字段 → schema_status=FAIL（阻断正式 run）；
缺 R1 → WARN；校验写入 data_quality / inputs。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DICT = _ROOT / "deploy" / "data" / "valuation" / "indicator_dictionary.yaml"

# 输入侧别名：loaded 可能用 shares 而非 total_shares
_FIELD_ALIASES_IN_PAYLOAD = {
    "total_shares": ("total_shares", "shares"),
    "float_shares": ("float_shares",),
    "np_parent": ("np_parent",),
    "np_adj": ("np_adj", "np_deducted"),
    "close": ("close",),
    "report_date": ("report_date",),
    "publish_date": ("publish_date",),
    "bps": ("bps",),
    "currency": ("currency",),
}


@lru_cache(maxsize=4)
def load_indicator_dictionary(path: str | None = None) -> dict[str, Any]:
    fp = Path(path) if path else _DEFAULT_DICT
    if not fp.is_file():
        return {
            "version": "missing",
            "fields": {},
            "meta_defaults": {"currency": "CNY", "consolidation": "consolidated"},
            "error": f"dictionary not found: {fp}",
        }
    data = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
    data["_path"] = str(fp)
    return data


def _present(payload: dict[str, Any], field: str) -> bool:
    keys = _FIELD_ALIASES_IN_PAYLOAD.get(field, (field,))
    for k in keys:
        v = payload.get(k)
        if v is None or v == "":
            continue
        if isinstance(v, float) and v != v:
            continue
        return True
    return False


def validate_inputs_against_dictionary(
    payload: dict[str, Any],
    *,
    dictionary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """校验 loaded/fund 输入；返回 schema 结果。"""
    dic = dictionary or load_indicator_dictionary()
    fields = dic.get("fields") or {}
    defaults = dic.get("meta_defaults") or {}
    missing_r0: list[str] = []
    missing_r1: list[str] = []
    present: list[str] = []
    unit_map: dict[str, str] = {}

    for name, spec in fields.items():
        if not isinstance(spec, dict):
            continue
        level = str(spec.get("required_level") or "R2")
        unit_map[name] = str(spec.get("unit") or "")
        if _present(payload, name):
            present.append(name)
            continue
        # currency 可用默认
        if name == "currency" and defaults.get("currency"):
            present.append(name)
            continue
        if level == "R0":
            missing_r0.append(name)
        elif level == "R1":
            missing_r1.append(name)

    if missing_r0:
        status = "FAIL"
    elif missing_r1:
        status = "WARN"
    else:
        status = "PASS"

    currency = payload.get("currency") or defaults.get("currency") or "CNY"
    consolidation = (
        payload.get("consolidation")
        or defaults.get("consolidation")
        or dic.get("consolidation")
        or "consolidated"
    )
    period_type = payload.get("period_type") or "unknown"

    return {
        "status": status,  # PASS | WARN | FAIL
        "dictionary_version": dic.get("version"),
        "dictionary_path": dic.get("_path") or "",
        "currency": currency,
        "consolidation": consolidation,
        "period_type": period_type,
        "unit_system": defaults.get("unit_system") or "CNY",
        "missing_r0": missing_r0,
        "missing_r1": missing_r1,
        "present_fields": present,
        "units": {k: unit_map[k] for k in present if k in unit_map},
        "blocks_formal": status == "FAIL",
        "note": (
            "Schema FAIL 阻断正式结论；缺 R1 仅 WARN。"
            if status != "PASS"
            else "字典校验通过"
        ),
    }


def apply_schema_to_data_quality(
    data_quality: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, Any]:
    """把 Schema 结果并入 data_quality；FAIL → HOLD（不可正式）。"""
    dq = dict(data_quality or {})
    warnings = list(dq.get("warnings") or [])
    dq["schema"] = schema

    if schema.get("missing_r0"):
        msg = f"SCHEMA_R0_MISSING：{','.join(schema['missing_r0'])}"
        if msg not in warnings:
            warnings.append(msg)
    if schema.get("missing_r1"):
        msg = f"SCHEMA_R1_MISSING：{','.join(schema['missing_r1'])}"
        if msg not in warnings:
            warnings.append(msg)

    if schema.get("status") == "FAIL":
        # 不降到 REJECT（仍可出 DRAFT 研究稿），但 HOLD 阻断 APPROVED
        if dq.get("status") not in ("REJECT", "HOLD"):
            dq["status"] = "HOLD"
    elif schema.get("status") == "WARN" and dq.get("status") == "PASS":
        dq["status"] = "WARN"

    dq["warnings"] = warnings
    return dq
