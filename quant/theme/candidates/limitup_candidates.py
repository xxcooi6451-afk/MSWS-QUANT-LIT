"""连板高度型候选通道：适配 Legacy lianban / 题材成分涨停股。"""
from __future__ import annotations

from typing import Any

from quant.theme.candidates.pool import normalize_candidate
from quant.theme.structure.theme_roles import ROLE_LIMITUP_LEADER, classify_stock_role


def _i(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def discover_limitup_candidates(
    stocks: list[dict[str, Any]] | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
    asof: str | None = None,
    min_lbts: int = 1,
) -> list[dict[str, Any]]:
    """从题材涨停成分生成 LIMITUP 候选。"""
    rows = list(stocks or [])
    max_lb = max((_i(s.get("lbts") or s.get("lianban")) for s in rows), default=0)
    out: list[dict[str, Any]] = []
    for s in rows:
        lb = _i(s.get("lbts") or s.get("lianban") or s.get("board"))
        if lb < min_lbts:
            continue
        role = classify_stock_role(s, theme_max_lbts=max_lb)
        status = "WATCH"
        conf = 0.55
        evidence = [f"连板高度 {lb}"]
        if lb >= 2:
            status = "RESEARCH"
            conf = 0.7
            evidence.append("高度板进入重点研究")
        if role.get("stock_role") == ROLE_LIMITUP_LEADER:
            status = "CONDITION_PENDING"
            conf = 0.8
            evidence.append("题材连板龙头候选")
        if s.get("broke") or "炸" in str(s.get("board_type") or ""):
            evidence.append("存在炸板分歧")
            conf -= 0.15
        cand = normalize_candidate(
            {
                "stock_code": role.get("stock_code") or s.get("code"),
                "stock_name": role.get("stock_name") or s.get("name"),
                "theme_id": theme_id,
                "theme_name": theme_name,
                "stock_role": role.get("stock_role"),
                "candidate_status": status,
                "relative_strength": s.get("relative_strength") or s.get("rs"),
                "entry_condition": "回封或缩量确认后观察",
                "confirmation_condition": "次日不弱于板块且未断板崩塌",
                "invalidation_condition": "断板后弱势或题材退潮",
                "confidence": round(max(0.2, conf), 3),
                "supporting_evidence": evidence + list(role.get("evidence") or []),
                "raw": {"lbts": lb, "channel": "LIMITUP"},
            },
            channel="LIMITUP",
            asof=asof,
        )
        out.append(cand)
    out.sort(key=lambda x: (-_i((x.get("raw") or {}).get("lbts")), -(x.get("confidence") or 0)))
    return out


def _pipeline_block_rows(block: Any) -> list:
    if isinstance(block, list):
        return list(block)
    if isinstance(block, dict):
        return (
            list(block.get("top") or [])
            + list(block.get("watch") or [])
            + list(block.get("all_tiered") or [])
        )
    return []


def _append_pipeline_rows(
    stocks: list[dict[str, Any]], rows: list, pool_tag: str, seen: set[str]
) -> None:
    for stock in rows:
        if not isinstance(stock, dict):
            continue
        code = str(stock.get("code") or stock.get("stock_code") or "")
        if code and code in seen:
            continue
        if code:
            seen.add(code)
        row = dict(stock)
        row.setdefault("_overlap_pool", pool_tag)
        stocks.append(row)


def _pipeline_stocks(
    pipeline: dict[str, Any], theme_id: str, theme_name: str
) -> list[dict[str, Any]]:
    stocks: list[dict[str, Any]] = []
    for key in ("stocks", "candidates", "rows", "pool"):
        if isinstance(pipeline.get(key), list):
            return list(pipeline[key])
    seen: set[str] = set()
    for block_key, pool_tag in (
        ("yijiner", "一进二"),
        ("erjinsan", "二进三"),
        ("one_to_two", "一进二"),
        ("two_to_three", "二进三"),
    ):
        block = pipeline.get(block_key)
        _append_pipeline_rows(stocks, _pipeline_block_rows(block), pool_tag, seen)
    if stocks:
        return stocks
    for theme in pipeline.get("themes") or []:
        label = str(theme.get("theme") or theme.get("label") or theme_name)
        tid = str(theme.get("theme_id") or theme_id)
        for stock in theme.get("stocks") or []:
            row = dict(stock)
            row.setdefault("theme_name", label)
            row.setdefault("theme_id", tid)
            stocks.append(row)
    return stocks


def _group_by_theme(
    stocks: list[dict[str, Any]], theme_id: str, theme_name: str
) -> dict[tuple[str, str], list]:
    groups: dict[tuple[str, str], list] = {}
    for stock in stocks:
        tid = str(stock.get("theme_id") or theme_id)
        name = str(stock.get("theme_name") or stock.get("theme") or theme_name)
        groups.setdefault((tid, name), []).append(stock)
    return groups


def adapt_legacy_pipeline_rows(
    pipeline: dict[str, Any] | list | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
    asof: str | None = None,
) -> list[dict[str, Any]]:
    """把 Legacy pipeline_v2 / lianban 结果压成统一候选行。"""
    if pipeline is None:
        return []
    stocks: list[dict[str, Any]] = []
    if isinstance(pipeline, list):
        stocks = list(pipeline)
    elif isinstance(pipeline, dict):
        for key in ("stocks", "candidates", "rows", "pool"):
            if isinstance(pipeline.get(key), list):
                stocks = list(pipeline[key])
                break
        stocks = _pipeline_stocks(pipeline, theme_id, theme_name)
    by_theme = _group_by_theme(stocks, theme_id, theme_name)
    out: list[dict[str, Any]] = []
    if not by_theme:
        return discover_limitup_candidates(
            stocks, theme_id=theme_id, theme_name=theme_name, asof=asof
        )
    for (tid, tname), group in by_theme.items():
        out.extend(
            discover_limitup_candidates(
                group, theme_id=tid, theme_name=tname, asof=asof
            )
        )
    return out
