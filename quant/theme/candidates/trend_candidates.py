"""趋势核心型候选通道。"""
from __future__ import annotations

from typing import Any

from quant.theme.candidates.pool import normalize_candidate
from quant.theme.structure.theme_roles import ROLE_TREND_LEADER, classify_stock_role


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _trend_eligible(ma: bool, rs: float, dd: float, lb: int) -> bool:
    if lb >= 3:
        return False
    if not (ma or rs >= 65):
        return False
    return dd <= 0.25 or rs >= 80


def _trend_evidence(
    ma: bool, rs: float, dd: float, amount_persist: float
) -> tuple[list[str], float]:
    evidence = []
    confidence = 0.5
    if ma:
        evidence.append("均线结构对齐")
        confidence += 0.12
    if rs >= 65:
        evidence.append(f"相对强度 {rs:.1f}")
        confidence += 0.1
    if dd <= 0.15:
        evidence.append(f"回撤可控 {dd:.2f}")
        confidence += 0.08
    if amount_persist >= 3:
        evidence.append("成交额持续")
        confidence += 0.08
    return evidence, confidence


def discover_trend_candidates(
    stocks: list[dict[str, Any]] | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
    asof: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in stocks or []:
        rs = _f(s.get("relative_strength") or s.get("rs") or s.get("strength"))
        ma = bool(s.get("ma_align") or s.get("trend_ok"))
        dd = _f(s.get("drawdown") or s.get("max_dd"), default=1.0)
        try:
            lb = int(s.get("lbts") or s.get("lianban") or 0)
        except (TypeError, ValueError):
            lb = 0
        amt_persist = _f(s.get("amount_persist") or s.get("amt_streak"))
        if not _trend_eligible(ma, rs, dd, lb):
            continue
        role = classify_stock_role(s)
        evidence, conf = _trend_evidence(ma, rs, dd, amt_persist)
        status = "RESEARCH" if role.get("stock_role") == ROLE_TREND_LEADER else "WATCH"
        if status == "RESEARCH":
            conf += 0.05
        out.append(
            normalize_candidate(
                {
                    "stock_code": role.get("stock_code") or s.get("code"),
                    "stock_name": role.get("stock_name") or s.get("name"),
                    "theme_id": theme_id,
                    "theme_name": theme_name,
                    "stock_role": role.get("stock_role"),
                    "candidate_status": status,
                    "relative_strength": rs or None,
                    "entry_condition": "回踩均线不破且量能不塌",
                    "confirmation_condition": "板块同步走强且 RS 维持",
                    "invalidation_condition": "跌破关键均线或题材退潮",
                    "confidence": round(min(0.92, conf), 3),
                    "supporting_evidence": evidence,
                    "raw": {"channel": "TREND", "drawdown": dd, "ma_align": ma},
                },
                channel="TREND",
                asof=asof,
            )
        )
    out.sort(key=lambda x: -(x.get("confidence") or 0))
    return out
