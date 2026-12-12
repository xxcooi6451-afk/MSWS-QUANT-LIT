"""SIRE 功能开关：环境变量，缺省开启浪 1 能力；异常路径可关闭降级。"""
from __future__ import annotations

import os
from typing import Any

_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}

# 浪 1–2 默认值（与 V2.0 方案一致）
_DEFAULTS: dict[str, bool] = {
    "SIRE_BARS_STOCKDB_FIRST": True,
    "SIRE_EVIDENCE_PROJECTION": True,
    "SIRE_MERGE_MAIN_FORCE": True,
    "SIRE_MERGE_VALUATION": True,
    "SIRE_MERGE_QUANT_ML": True,
    "SIRE_ROUTING": True,
    "SIRE_STOCK_HYPOTHESIS": True,
    "SIRE_CONFLICT_CLASSIFIER": True,
    "SIRE_DEEP_ASYNC": True,
    "SIRE_QUALITY_METRICS": True,
}


def sire_flag(name: str, *, default: bool | None = None) -> bool:
    """读取 SIRE_* 开关；未设置时用方案默认值。"""
    key = str(name or "").strip().upper()
    raw = os.environ.get(key)
    if raw is None or str(raw).strip() == "":
        if default is not None:
            return bool(default)
        return bool(_DEFAULTS.get(key, False))
    val = str(raw).strip().lower()
    if val in _TRUE:
        return True
    if val in _FALSE:
        return False
    return bool(_DEFAULTS.get(key, default if default is not None else False))


def flag_snapshot() -> dict[str, Any]:
    """供 API / 调试透出当前开关状态。"""
    return {k: sire_flag(k) for k in _DEFAULTS}


__all__ = ["sire_flag", "flag_snapshot"]
