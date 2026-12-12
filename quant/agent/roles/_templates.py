"""从数据文件取角色文案 / 阈值的薄封装。"""
from __future__ import annotations

from typing import Any

from quant.agent.research_data import fmt, load_role_verdicts, load_taxonomies


def tax() -> dict[str, Any]:
    data = load_taxonomies()
    return data if isinstance(data, dict) else {}


def verdicts(role: str) -> dict[str, Any]:
    raw = load_role_verdicts().get(role)
    if raw is None:
        return {}
    return raw if isinstance(raw, dict) else {}


def pick(bucket: dict[str, Any], key: str, **kwargs: Any) -> str:
    text = ""
    if isinstance(bucket, dict):
        text = str(bucket.get(key) or "")
    return fmt(text, **kwargs) if text else ""


def thr(group: str, key: str, default: float) -> float:
    raw = (tax().get(group) or {})
    if not isinstance(raw, dict) or key not in raw:
        return default
    try:
        return float(raw[key])
    except (TypeError, ValueError):
        return default
