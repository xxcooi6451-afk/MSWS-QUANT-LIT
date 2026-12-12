"""多角色研究 / 策略剧本的数据文件加载器。

权威目录：``deploy/data/research/``（可用环境变量 ``VIBE_RESEARCH_DATA`` 覆盖）。
代码只读 JSON；阈值、文案、映射改数据文件即可，不必改 Python。
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_CACHE: dict[str, dict[str, Any]] = {}

_KNOWN = (
    "playbook",
    "labels",
    "case_identity",
    "taxonomies",
    "t1_ops",
    "role_verdicts",
    "ui_labels",
    "backtest_brief",
)


def research_data_dir() -> Path:
    override = (os.environ.get("VIBE_RESEARCH_DATA") or "").strip()
    if override:
        return Path(override)
    # quant/agent/research_data.py → repo root
    root = Path(__file__).resolve().parents[2]
    return root / "deploy" / "data" / "research"


def _load_file(name: str) -> dict[str, Any]:
    path = research_data_dir() / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"research data missing: {path} "
            f"(set VIBE_RESEARCH_DATA or restore deploy/data/research/{name}.json)"
        )
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise TypeError(f"research data root must be object: {path}")
    return raw


def load_research_data(name: str, *, refresh: bool = False) -> dict[str, Any]:
    """加载并缓存一份 research 数据文件（去掉 ``_`` 注释键的浅拷贝）。"""
    key = str(name).strip()
    if key not in _KNOWN:
        raise KeyError(f"unknown research data name: {key}; known={_KNOWN}")
    with _LOCK:
        if not refresh and key in _CACHE:
            return dict(_CACHE[key])
        data = _load_file(key)
        cleaned = {k: v for k, v in data.items() if not str(k).startswith("_")}
        _CACHE[key] = cleaned
        return dict(cleaned)


def clear_research_data_cache() -> None:
    with _LOCK:
        _CACHE.clear()
    load_playbook.cache_clear()
    load_labels.cache_clear()
    load_case_identity.cache_clear()
    load_taxonomies.cache_clear()
    load_t1_ops.cache_clear()
    load_role_verdicts.cache_clear()
    load_ui_labels.cache_clear()
    load_backtest_brief.cache_clear()


def fmt(template: str, **kwargs: Any) -> str:
    """安全 format：缺键保留原文，不抛错。"""
    text = str(template or "")
    if not text or "{" not in text:
        return text

    class _Safe(dict[str, str]):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    try:
        return text.format_map(_Safe(**kwargs))
    except Exception:
        return text


@lru_cache(maxsize=1)
def load_playbook() -> dict[str, Any]:
    return load_research_data("playbook")


@lru_cache(maxsize=1)
def load_labels() -> dict[str, Any]:
    data = load_research_data("labels")
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def load_case_identity() -> dict[str, Any]:
    return load_research_data("case_identity")


@lru_cache(maxsize=1)
def load_taxonomies() -> dict[str, Any]:
    return load_research_data("taxonomies")


@lru_cache(maxsize=1)
def load_t1_ops() -> dict[str, Any]:
    return load_research_data("t1_ops")


@lru_cache(maxsize=1)
def load_role_verdicts() -> dict[str, Any]:
    return load_research_data("role_verdicts")


@lru_cache(maxsize=1)
def load_ui_labels() -> dict[str, Any]:
    return load_research_data("ui_labels")


@lru_cache(maxsize=1)
def load_backtest_brief() -> dict[str, Any]:
    return load_research_data("backtest_brief")


def label(group: str, key: str, default: str | None = None) -> str:
    labels = load_labels()
    bucket = labels.get(group) or {}
    if isinstance(bucket, dict) and key in bucket:
        return str(bucket[key])
    return default if default is not None else str(key or "")


__all__ = [
    "research_data_dir",
    "load_research_data",
    "clear_research_data_cache",
    "fmt",
    "load_playbook",
    "load_labels",
    "load_case_identity",
    "load_taxonomies",
    "load_t1_ops",
    "load_role_verdicts",
    "load_ui_labels",
    "load_backtest_brief",
    "label",
]
