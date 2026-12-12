"""统一候选池：四通道结果合并，保留来源；状态非买入指令。"""
from __future__ import annotations

import hashlib
from typing import Any

CHANNELS = ("LIMITUP", "TREND", "LOW_POSITION", "INDUSTRY_CHAIN")

CANDIDATE_STATUS = (
    "WATCH",
    "RESEARCH",
    "CONDITION_PENDING",
    "CONFIRMED_FOR_REVIEW",
    "INVALIDATED",
    "EXCLUDED",
    "DATA_EXCEPTION",
)


def make_candidate_id(
    stock_code: str,
    theme_id: str,
    channel: str,
    asof: str | None = None,
) -> str:
    raw = f"{stock_code}|{theme_id}|{channel}|{asof or ''}"
    return "CAD_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12].upper()


def _candidate_identity(
    row: dict[str, Any], channel: str, asof: str | None
) -> dict[str, Any]:
    code = "".join(
        c for c in str(row.get("stock_code") or row.get("code") or "") if c.isdigit()
    )[-6:]
    theme_id = str(row.get("theme_id") or "")
    normalized_channel = str(channel or row.get("candidate_channel") or "").upper()
    if normalized_channel not in CHANNELS:
        normalized_channel = "LIMITUP"
    status = str(row.get("candidate_status") or "WATCH").upper()
    if status not in CANDIDATE_STATUS:
        status = "WATCH"
    return {
        "candidate_id": row.get("candidate_id")
        or make_candidate_id(code, theme_id, normalized_channel, asof),
        "stock_code": code,
        "theme_id": theme_id,
        "candidate_channel": normalized_channel,
        "candidate_status": status,
    }


def normalize_candidate(
    row: dict[str, Any],
    *,
    channel: str,
    asof: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    identity = _candidate_identity(row, channel, asof)
    return {
        **identity,
        "stock_name": row.get("stock_name") or row.get("name") or "",
        "theme_name": row.get("theme_name") or "",
        "stock_role": row.get("stock_role"),
        "structure_state": row.get("structure_state"),
        "relative_strength": row.get("relative_strength"),
        "liquidity_status": row.get("liquidity_status") or "UNKNOWN",
        "entry_condition": row.get("entry_condition") or "",
        "confirmation_condition": row.get("confirmation_condition") or "",
        "invalidation_condition": row.get("invalidation_condition") or "",
        "risk_flags": list(row.get("risk_flags") or []),
        "confidence": row.get("confidence"),
        "supporting_evidence": list(row.get("supporting_evidence") or row.get("evidence") or []),
        "contradicting_evidence": list(row.get("contradicting_evidence") or []),
        "explain": row.get("explain") or {},
        "asof": asof or row.get("asof"),
        "run_id": run_id or row.get("run_id"),
        "raw": row.get("raw"),
    }


def merge_candidate_pool(
    *channel_lists: list[dict[str, Any]],
    asof: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """合并多通道；同股同题材同通道去重保留更高置信度。"""
    merged: dict[str, dict[str, Any]] = {}
    for lst in channel_lists:
        for row in lst or []:
            ch = str(row.get("candidate_channel") or "LIMITUP")
            norm = normalize_candidate(row, channel=ch, asof=asof, run_id=run_id)
            key = f"{norm['stock_code']}|{norm['theme_id']}|{norm['candidate_channel']}"
            prev = merged.get(key)
            if not prev or float(norm.get("confidence") or 0) >= float(prev.get("confidence") or 0):
                merged[key] = norm
    rows = list(merged.values())
    rows.sort(
        key=lambda r: (
            0 if r.get("candidate_status") == "CONFIRMED_FOR_REVIEW" else 1,
            0 if r.get("candidate_status") == "RESEARCH" else 1,
            -(float(r.get("confidence") or 0)),
            r.get("stock_code") or "",
        )
    )
    by_ch: dict[str, int] = dict.fromkeys(CHANNELS, 0)
    for r in rows:
        by_ch[r["candidate_channel"]] = by_ch.get(r["candidate_channel"], 0) + 1
    return {
        "candidates": rows,
        "n": len(rows),
        "by_channel": by_ch,
        "asof": asof,
        "run_id": run_id,
        "rule_version": "candidate-pool-p2-2026.12",
    }
