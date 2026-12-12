"""概练题材只读挂接 StockDB×TDX 概念资金方向。

不改写 zt_reason / 天梯 theme 命名；匹配失败时 fund_hit=false。
生产排序保持 ranking_integration=disabled。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from quant.analysis.stockdb_fund_flow import (
    DIRECTION_SCHEMA_VERSION,
    _optional_finite,
)
from quant.analysis.theme_alias import normalize_theme_label

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_FUND_DIR = _REPO / "outputs" / "theme_fund" / "full"

_DIRECTION_KEYS = (
    "main_in",
    "main_out",
    "retail_in",
    "retail_out",
    "net_inflow",
    "main_force_inflow",
    "retail_inflow",
    "flow_bias",
    "flow_direction",
    "in_out_intensity",
    "in_out_coverage_rate",
    "coverage_rate",
    "member_count",
    "covered_members",
    "concept_id",
    "layer",
)


def load_concept_fund_index(
    trade_date: str,
    *,
    fund_dir: str | Path | None = None,
    prefer_narrow: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """按规范名索引当日 L2 概念资金；优先窄概念切片。"""
    d8 = "".join(ch for ch in str(trade_date) if ch.isdigit())[:8]
    root = Path(fund_dir) if fund_dir is not None else _DEFAULT_FUND_DIR
    candidates: list[Path] = []
    if prefer_narrow:
        candidates.append(root / f"stockdb_tdx_concept_narrow_{d8}.json")
    candidates.append(root / f"stockdb_tdx_concept_{d8}.json")
    # 兼容非 full 子目录落盘
    if root.name == "full":
        parent = root.parent
        if prefer_narrow:
            candidates.append(parent / f"stockdb_tdx_concept_narrow_{d8}.json")
        candidates.append(parent / f"stockdb_tdx_concept_{d8}.json")

    payload: dict[str, Any] | None = None
    path_used: Path | None = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(raw, dict) and isinstance(raw.get("items"), list):
            payload = raw
            path_used = path
            break

    meta: dict[str, Any] = {
        "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}" if len(d8) == 8 else str(trade_date),
        "fund_file": str(path_used) if path_used else None,
        "source": "stockdb_tdx",
        "direction_schema_version": DIRECTION_SCHEMA_VERSION,
        "ranking_integration": "disabled",
        "research_only": True,
        "available": payload is not None,
    }
    if payload is None:
        return {}, meta

    file_meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    meta.update({
        "membership_mode": file_meta.get("membership_mode"),
        "membership_condition": payload.get("membership_condition")
        or file_meta.get("membership_condition"),
        "multi_membership_overlap": file_meta.get("multi_membership_overlap", True),
        "layer": payload.get("layer") or file_meta.get("layer") or "L2",
        "concept_count": len(payload.get("items") or []),
    })

    index: dict[str, dict[str, Any]] = {}
    for row in payload.get("items") or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        norm = normalize_theme_label(name)
        if not norm:
            continue
        # 同名多条时保留覆盖更高者
        prev = index.get(norm)
        if prev is not None:
            prev_cov = float(prev.get("coverage_rate") or 0)
            cur_cov = float(row.get("coverage_rate") or 0)
            if cur_cov < prev_cov:
                continue
        index[norm] = dict(row)
    meta["indexed_names"] = len(index)
    return index, meta


def _direction_block(snap: dict[str, Any] | None) -> dict[str, Any]:
    if snap is None:
        return {
            "fund_hit": False,
            "source": "stockdb_tdx",
            "flow_direction": "unknown",
            "ranking_integration": "disabled",
        }
    block: dict[str, Any] = {
        "fund_hit": True,
        "source": "stockdb_tdx",
        "ranking_integration": "disabled",
        "direction_schema_version": DIRECTION_SCHEMA_VERSION,
    }
    for key in _DIRECTION_KEYS:
        if key in snap:
            block[key] = snap.get(key)
    if block.get("flow_direction") is None:
        block["flow_direction"] = "unknown"
    return block


def match_concept_fund(
    label: str,
    fund_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """同名匹配：规范名精确；再试去「概念」后精确。不做模糊包含。"""
    raw = str(label or "").strip()
    if not raw:
        return None
    canon = normalize_theme_label(raw)
    for key in (canon, raw, raw.removesuffix("概念"), (canon or "").removesuffix("概念")):
        if key and key in fund_by_name:
            return fund_by_name[key]
    if canon:
        for name, snap in fund_by_name.items():
            if normalize_theme_label(name) == canon:
                return snap
    return None


def attach_fund_direction(
    themes: Iterable[dict[str, Any]],
    *,
    trade_date: str,
    fund_dir: str | Path | None = None,
    prefer_narrow: bool = True,
    label_keys: tuple[str, ...] = ("label", "theme", "name"),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """为概练题材附加 fund_direction 块；不改 label/theme 文本。"""
    fund_by_name, fund_meta = load_concept_fund_index(
        trade_date, fund_dir=fund_dir, prefer_narrow=prefer_narrow
    )
    hit = 0
    out: list[dict[str, Any]] = []
    for theme in themes:
        row = dict(theme)
        label = ""
        for key in label_keys:
            label = str(row.get(key) or "").strip()
            if label:
                break
        snap = match_concept_fund(label, fund_by_name) if fund_by_name else None
        block = _direction_block(snap)
        row["fund_direction"] = block
        row["fund_hit"] = bool(block.get("fund_hit"))
        if block.get("fund_hit"):
            hit += 1
        out.append(row)

    meta = {
        **fund_meta,
        "fund_hit_n": hit,
        "fund_theme_n": len(out),
        "fund_hit_rate": round(hit / len(out), 6) if out else None,
        "ranking_integration": "disabled",
        "research_only": True,
        "note": "只读挂接；题材名仍来自 zt_reason/概练，不进生产排序",
    }
    return out, meta


def extract_zt_reason_labels(rows: Iterable[dict[str, Any]]) -> list[str]:
    """从 zt_reason 行提取去重题材名（保持首次出现顺序）。"""
    seen: set[str] = set()
    out: list[str] = []
    for row in rows:
        for key in ("theme", "reason", "label", "name"):
            raw = str(row.get(key) or "").strip()
            if not raw:
                continue
            # 多题材用 + / 、 分隔时取整段与分段
            parts = [raw]
            for sep in ("+", "、", "/", "|", ","):
                if sep in raw:
                    parts = [p.strip() for p in raw.split(sep) if p.strip()]
                    break
            for part in parts:
                lab = normalize_theme_label(part) or part
                if lab and lab not in seen:
                    seen.add(lab)
                    out.append(lab)
            break
    return out


def enrich_zt_reason_labels(
    labels: Iterable[str],
    *,
    trade_date: str,
    fund_dir: str | Path | None = None,
    prefer_narrow: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把 zt_reason 题材名列表挂上资金方向。"""
    themes = [{"label": str(lab).strip()} for lab in labels if str(lab or "").strip()]
    return attach_fund_direction(
        themes,
        trade_date=trade_date,
        fund_dir=fund_dir,
        prefer_narrow=prefer_narrow,
    )


def identity_main_in_out_ok(
    row: dict[str, Any],
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1.0,
) -> bool | None:
    """校验 main_in - main_out ≈ net_inflow（StockDB 主力净额，有覆盖时）。

    返回 True/False；缺字段返回 None（跳过）。
    """
    main_in = _optional_finite(row.get("main_in"))
    main_out = _optional_finite(row.get("main_out"))
    net = _optional_finite(row.get("net_inflow"))
    if main_in is None or main_out is None or net is None:
        return None
    delta = abs((float(main_in) - float(main_out)) - float(net))
    scale = max(abs(float(net)), abs(float(main_in)) + abs(float(main_out)), 1.0)
    return delta <= max(abs_tol, rel_tol * scale)


__all__ = [
    "attach_fund_direction",
    "enrich_zt_reason_labels",
    "extract_zt_reason_labels",
    "identity_main_in_out_ok",
    "load_concept_fund_index",
    "match_concept_fund",
]
