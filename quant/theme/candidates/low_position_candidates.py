"""低位启动型候选通道。"""
from __future__ import annotations

from typing import Any

from quant.theme.candidates.pool import normalize_candidate
from quant.theme.structure.theme_roles import ROLE_LOW_START, classify_stock_role


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _low_position_eligible(
    days: int, pct: float, turn: float, lb: int, platform: bool
) -> bool:
    if days > 10 and not platform:
        return False
    if lb >= 2:
        return False
    if pct < 3 and not platform:
        return False
    return turn >= 2 or platform


def _low_position_evidence(
    days: int, pct: float, turn: float, platform: bool, theme_sync: bool
) -> tuple[list[str], float]:
    evidence = [f"距阶段低点 {days} 日"]
    confidence = 0.48
    if platform:
        evidence.append("平台突破")
        confidence += 0.15
    if pct >= 5:
        evidence.append(f"涨幅 {pct:.1f}%")
        confidence += 0.1
    if theme_sync:
        evidence.append("题材同步启动")
        confidence += 0.08
    if turn >= 5:
        evidence.append(f"换手抬升 {turn:.1f}%")
        confidence += 0.05
    return evidence, confidence


def discover_low_position_candidates(
    stocks: list[dict[str, Any]] | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
    asof: str | None = None,
    theme_sync: bool = True,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in stocks or []:
        days = _i(s.get("days_from_low") or s.get("low_days"), default=99)
        pct = _f(s.get("pct_chg") or s.get("change_pct"))
        turn = _f(s.get("turnover_pct") or s.get("turnover"))
        lb = _i(s.get("lbts") or s.get("lianban"))
        platform = bool(s.get("platform_break") or s.get("breakout"))
        if not _low_position_eligible(days, pct, turn, lb, platform):
            continue
        role = classify_stock_role(s)
        evidence, conf = _low_position_evidence(days, pct, turn, platform, theme_sync)
        status = (
            "CONDITION_PENDING"
            if role.get("stock_role") == ROLE_LOW_START or platform
            else "WATCH"
        )
        out.append(
            normalize_candidate(
                {
                    "stock_code": role.get("stock_code") or s.get("code"),
                    "stock_name": role.get("stock_name") or s.get("name"),
                    "theme_id": theme_id,
                    "theme_name": theme_name,
                    "stock_role": role.get("stock_role"),
                    "candidate_status": status,
                    "entry_condition": "突破后回踩确认不破平台",
                    "confirmation_condition": "放量站稳且板块未退潮",
                    "invalidation_condition": "假突破跌回平台下沿",
                    "confidence": round(min(0.9, conf), 3),
                    "supporting_evidence": evidence,
                    "raw": {
                        "channel": "LOW_POSITION",
                        "days_from_low": days,
                        "platform_break": platform,
                    },
                },
                channel="LOW_POSITION",
                asof=asof,
            )
        )
    out.sort(key=lambda x: -(x.get("confidence") or 0))
    return out
