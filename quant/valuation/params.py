"""加载估值参数（YAML，可版本化）。"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT = _ROOT / "deploy" / "data" / "valuation" / "model_parameters.yaml"

_FALLBACK: dict[str, Any] = {
    "system": {"model_version": "1.0.0", "parameter_version": "default"},
    "valuation": {
        "pe": {
            "calibration_status": "uncalibrated",
            "stable_base": 18.0,
            "growth_base": 28.0,
            "cyclical_base": 12.0,
            "bear_mult": 0.75,
            "bull_mult": 1.25,
            "cycle_years": 5,
        },
        "dividend": {
            "target_yield": 0.03,
            "actual_yield_cap": 0.03,
            "default_payout": 0.35,
        },
        "dcf": {"wacc": 0.09, "g": 0.03, "years": 5},
        "pb": {"stable_base": 2.0, "cyclical_base": 1.2},
    },
    "company_type_rules": {
        "growth_roe_min": 12,
        "growth_rev_min": 15,
        "cyclical_debt_min": 55,
    },
    "profit": {
        "quarterly_annualization_allowed": False,
        "adjustment_requires_evidence": True,
    },
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_yaml(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        import yaml

        data = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001 — 解析失败需上报
        return None, f"YAML 解析失败: {exc}"
    if data is None:
        return {}, None
    if not isinstance(data, dict):
        return None, "YAML 根节点必须为 mapping"
    return data, None


def _resolve_path(path: str | None = None) -> Path:
    raw_path = (path or os.environ.get("VIBE_VALUATION_PARAMS") or "").strip()
    return Path(raw_path) if raw_path else _DEFAULT


@lru_cache(maxsize=8)
def load_parameters_result(path: str | None = None) -> dict[str, Any]:
    """严格加载：失败时 ok=False，成功时带 content_hash。"""
    p = _resolve_path(path)
    meta_path = str(p)
    if not p.is_file():
        # 缺省文件：允许内置回退，但标记未落盘
        return {
            "ok": True,
            "params": dict(_FALLBACK),
            "path": meta_path,
            "content_hash": "builtin_default",
            "error": None,
            "source": "builtin",
        }
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        return {
            "ok": False,
            "params": {},
            "path": meta_path,
            "content_hash": "",
            "error": f"参数文件不可读: {exc}",
            "source": "file",
        }
    data, err = _parse_yaml(text)
    if err or data is None:
        return {
            "ok": False,
            "params": {},
            "path": meta_path,
            "content_hash": _sha256_text(text),
            "error": err or "参数解析失败",
            "source": "file",
        }
    # 最小结构校验
    if "valuation" in data and not isinstance(data.get("valuation"), dict):
        return {
            "ok": False,
            "params": {},
            "path": meta_path,
            "content_hash": _sha256_text(text),
            "error": "valuation 必须为 mapping",
            "source": "file",
        }
    return {
        "ok": True,
        "params": data,
        "path": meta_path,
        "content_hash": _sha256_text(text),
        "error": None,
        "source": "file",
    }


def load_parameters(path: str | None = None) -> dict[str, Any]:
    """兼容旧调用：仅返回 params 字典（失败时为空 dict，由 engine 用 result 判定）。"""
    return dict(load_parameters_result(path).get("params") or {})


def clear_params_cache() -> None:
    load_parameters_result.cache_clear()
