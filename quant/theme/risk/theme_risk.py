"""四级风险 + 否决：数据/交易异常不得靠提分抵消。"""
from __future__ import annotations

from typing import Any

RISK_LEVELS = ("NORMAL", "WATCH", "ELEVATED", "HIGH", "BLOCKED")


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def assess_market_risk(market: dict[str, Any] | None) -> dict[str, Any]:
    m = market or {}
    state = str(m.get("market_state") or "")
    flags: list[dict[str, Any]] = []
    level = "NORMAL"
    if state == "RETREAT":
        level = "HIGH"
        flags.append(
            {
                "risk_type": "MARKET_RETREAT",
                "level": "HIGH",
                "scope": "market",
                "evidence": ["市场环境 RETREAT"],
                "action": "降低研究优先级，限制 CONFIRMED_FOR_REVIEW",
            }
        )
    elif state == "OVERHEATED":
        level = "ELEVATED"
        flags.append(
            {
                "risk_type": "MARKET_OVERHEAT",
                "level": "ELEVATED",
                "scope": "market",
                "evidence": ["市场过热"],
                "action": "提高确认门槛",
            }
        )
    elif state == "CHAOTIC":
        level = "WATCH"
        flags.append(
            {
                "risk_type": "MARKET_CHAOTIC",
                "level": "WATCH",
                "scope": "market",
                "evidence": ["市场混沌"],
                "action": "观察为主",
            }
        )
    return {"level": level, "flags": flags, "market_state": state or None}


def assess_theme_risk(theme: dict[str, Any] | None) -> dict[str, Any]:
    t = theme or {}
    flags: list[dict[str, Any]] = []
    level = "NORMAL"
    ml = (t.get("mainline") or {}) if isinstance(t.get("mainline"), dict) else {}
    life = str(ml.get("lifecycle") or t.get("lifecycle") or "")
    dq = str((t.get("data_quality") or {}).get("status") or t.get("quality_status") or "")
    if dq == "FAIL":
        level = "BLOCKED"
        flags.append(
            {
                "risk_type": "THEME_DATA_FAIL",
                "level": "BLOCKED",
                "scope": "theme",
                "evidence": ["题材数据质量 FAIL"],
                "action": "禁止正式题材评价",
            }
        )
    if life in ("FADE", "ENDED", "fade"):
        level = _max_level(level, "ELEVATED")
        flags.append(
            {
                "risk_type": "THEME_FADE",
                "level": "ELEVATED",
                "scope": "theme",
                "evidence": [f"生命周期 {life}"],
                "action": "限制新开候选升级",
            }
        )
    struct = str(t.get("structure_state") or "")
    if struct in ("LEADER_WEAK_CORE_STRONG", "CORE_WEAK_THEME_ACTIVE"):
        level = _max_level(level, "WATCH")
        flags.append(
            {
                "risk_type": "THEME_STRUCTURE_SHIFT",
                "level": "WATCH",
                "scope": "theme",
                "evidence": [struct],
                "action": "关注结构切换",
            }
        )
    return {"level": level, "flags": flags}


def _candidate_data_liquidity(
    candidate: dict[str, Any], level: str, status: str, flags: list[dict[str, Any]]
) -> tuple[str, str]:
    if not candidate.get("stock_code") or len(str(candidate.get("stock_code"))) != 6:
        level = "BLOCKED"
        flags.append(
            {
                "risk_type": "DATA_CODE_INVALID",
                "level": "BLOCKED",
                "scope": "data",
                "evidence": ["股票代码缺失或非法"],
                "action": "DATA_EXCEPTION",
            }
        )
        status = "DATA_EXCEPTION"
    if candidate.get("candidate_channel") == "INDUSTRY_CHAIN" and status == "DATA_EXCEPTION":
        level = "BLOCKED"
    liq = str(candidate.get("liquidity_status") or "")
    amount = _f((candidate.get("raw") or {}).get("amount"))
    if liq == "INSUFFICIENT" or (amount is not None and 0 < amount < 1000):
        level = _max_level(level, "ELEVATED")
        flags.append(
            {
                "risk_type": "STOCK_LIQUIDITY",
                "level": "ELEVATED",
                "scope": "stock",
                "evidence": ["流动性不足"],
                "action": "不可进入可研究交易候选",
            }
        )
        if status in ("CONFIRMED_FOR_REVIEW", "RESEARCH"):
            status = "EXCLUDED"
    return level, status


def _candidate_vetoes(
    candidate: dict[str, Any],
    level: str,
    status: str,
    flags: list[dict[str, Any]],
    market_risk: dict[str, Any] | None,
    theme_risk: dict[str, Any] | None,
) -> tuple[str, str]:
    raw = candidate.get("raw") or {}
    if raw.get("broke") or "炸" in str(raw.get("board_type") or ""):
        level = _max_level(level, "WATCH")
        flags.append(
            {
                "risk_type": "STOCK_STRUCTURE_BREAK",
                "level": "WATCH",
                "scope": "stock",
                "evidence": ["炸板/结构分歧"],
                "action": "等待确认",
            }
        )
        if status == "CONFIRMED_FOR_REVIEW":
            status = "CONDITION_PENDING"
    market_level = (market_risk or {}).get("level") or "NORMAL"
    theme_level = (theme_risk or {}).get("level") or "NORMAL"
    if market_level == "HIGH" and status == "CONFIRMED_FOR_REVIEW":
        status = "RESEARCH"
        level = _max_level(level, "HIGH")
        flags.append(
            {
                "risk_type": "MARKET_VETO_DOWNGRADE",
                "level": "HIGH",
                "scope": "market",
                "evidence": ["市场高风险否决升级"],
                "action": "降级 RESEARCH",
            }
        )
    if theme_level == "BLOCKED":
        status = "EXCLUDED"
        level = "BLOCKED"
        flags.append(
            {
                "risk_type": "THEME_VETO",
                "level": "BLOCKED",
                "scope": "theme",
                "evidence": ["题材风险 BLOCKED"],
                "action": "EXCLUDED",
            }
        )
    elif theme_level == "ELEVATED" and status == "CONFIRMED_FOR_REVIEW":
        status = "CONDITION_PENDING"
        level = _max_level(level, "ELEVATED")
    return level, status


def assess_candidate_risk(
    candidate: dict[str, Any],
    *,
    market_risk: dict[str, Any] | None = None,
    theme_risk: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """返回风险结论；可改写 candidate_status（否决）。"""
    c = dict(candidate)
    flags: list[dict[str, Any]] = list(c.get("risk_flags") or [])
    level = "NORMAL"
    status = str(c.get("candidate_status") or "WATCH")

    level, status = _candidate_data_liquidity(c, level, status, flags)
    level, status = _candidate_vetoes(c, level, status, flags, market_risk, theme_risk)

    c["candidate_status"] = status
    c["risk_flags"] = flags
    c["risk_level"] = level
    return {
        "level": level,
        "flags": flags,
        "candidate": c,
        "vetoed": status in ("EXCLUDED", "INVALIDATED", "DATA_EXCEPTION"),
    }


def apply_risk_to_pool(
    pool: dict[str, Any],
    *,
    market: dict[str, Any] | None = None,
    themes_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    market_risk = assess_market_risk(market)
    themes_by_id = themes_by_id or {}
    out_rows = []
    all_flags = list(market_risk.get("flags") or [])
    for row in pool.get("candidates") or []:
        tid = str(row.get("theme_id") or "")
        tr = assess_theme_risk(themes_by_id.get(tid) or {"theme_id": tid})
        assessed = assess_candidate_risk(
            row, market_risk=market_risk, theme_risk=tr
        )
        out_rows.append(assessed["candidate"])
        all_flags.extend(assessed["flags"])
    overall = market_risk.get("level") or "NORMAL"
    for r in out_rows:
        overall = _max_level(overall, str(r.get("risk_level") or "NORMAL"))
    return {
        **pool,
        "candidates": out_rows,
        "n": len(out_rows),
        "risk": {
            "level": overall,
            "market": market_risk,
            "flags": all_flags[:50],
            "rule_version": "theme-risk-p2-2026.12",
        },
    }


def _max_level(a: str, b: str) -> str:
    try:
        return a if RISK_LEVELS.index(a) >= RISK_LEVELS.index(b) else b
    except ValueError:
        return b if b in RISK_LEVELS else a
