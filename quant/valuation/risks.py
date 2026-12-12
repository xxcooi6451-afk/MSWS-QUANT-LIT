"""风险引擎与硬停止（方案第十二章 / C12）。

规则：
- 硬停止与 HIGH 风险不可被「优点评分」抵消（C12-2）
- 风险列表化输出，分层：VETO / HIGH_REVIEW / INFO
"""
from __future__ import annotations

from typing import Any

# 全局硬停止：触发则 compute 应 BLOCKED（数据/利润准入）
_GLOBAL_BLOCK_STOPS = frozenset(
    {
        "DATA_HOLD",
        "PROFIT_HOLD",
        "CACHE_STALE",
        "SOURCE_DOWN",
        "NO_FUNDAMENTAL_ROW",
        "KEY_FIELDS_MISSING",
        "SHARES_MCAP_UNVERIFIED",
        "ADJUSTMENT_NO_EVIDENCE",
    }
)

_TIER_RANK = {"VETO": 0, "HIGH_REVIEW": 1, "INFO": 2}


def collect_hard_stops(
    data_quality: dict[str, Any],
    profit: dict[str, Any],
    valuations: dict[str, Any],
    inputs: dict[str, Any],
) -> list[str]:
    """对齐方案 12.2 的硬停止集合（去重保序）。"""
    stops = list(inputs.get("hard_stops") or [])
    _add_data_quality_stops(stops, data_quality, profit)
    _add_market_cap_stops(stops, inputs)
    _add_adjustment_stops(stops, profit)
    _add_valuation_stops(stops, valuations)
    return _dedupe_stops(stops)


def _add_data_quality_stops(
    stops: list[str], data_quality: dict[str, Any], profit: dict[str, Any]
) -> None:
    if data_quality.get("status") in ("HOLD", "REJECT") and "DATA_HOLD" not in stops:
        stops.append("DATA_HOLD")
    if profit.get("status") == "HOLD":
        stops.append("PROFIT_HOLD")


def _add_market_cap_stops(stops: list[str], inputs: dict[str, Any]) -> None:
    shares = inputs.get("shares") or inputs.get("total_shares")
    mcap = inputs.get("market_cap_total") or inputs.get("market_cap")
    close = inputs.get("close")
    if (
        close
        and (not shares or float(shares) <= 0)
        and not mcap
        and "SHARES_MCAP_UNVERIFIED" not in stops
    ):
        stops.append("SHARES_MCAP_UNVERIFIED")


def _add_adjustment_stops(stops: list[str], profit: dict[str, Any]) -> None:
    applied = profit.get("adjustments_applied") or []
    note = str(profit.get("note") or "")
    if "草稿" in note and applied and "ADJUSTMENT_NO_EVIDENCE" not in stops:
        stops.append("ADJUSTMENT_NO_EVIDENCE")
    warn_join = "；".join(str(w) for w in (profit.get("warnings") or []))
    if (
        ("无证据调整" in warn_join or "调整无证据" in warn_join)
        and "ADJUSTMENT_NO_EVIDENCE" not in stops
    ):
        stops.append("ADJUSTMENT_NO_EVIDENCE")


def _add_valuation_stops(stops: list[str], valuations: dict[str, Any]) -> None:
    for key in ("DCF", "DCF_FORMAL"):
        dcf = valuations.get(key) or {}
        if "E008" in str(dcf.get("reason") or "") or dcf.get("hard_stop") == "WACC_LE_G":
            if "WACC_LE_G" not in stops:
                stops.append("WACC_LE_G")
            break

    pe = valuations.get("PE") or {}
    pe_reason = str(pe.get("reason") or "")
    if pe.get("status") == "N/A" and "≤0" in pe_reason and (
        "利润基础=" in pe_reason or "P4=" in pe_reason
    ):
        stops.append("NEG_PROFIT_PE_BLOCKED")

    pe_cfg_missing = pe.get("status") == "N/A" and (
        "参数" in pe_reason or "非法" in pe_reason or "缺失" in pe_reason
    )
    if pe_cfg_missing:
        stops.append("MODEL_PARAM_EMPTY")


def _dedupe_stops(stops: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in stops:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def hard_stops_block_compute(stops: list[str]) -> bool:
    """仅全局准入类硬停止拉高 compute=BLOCKED；模型级 N/A 不停整票。"""
    return any(s in _GLOBAL_BLOCK_STOPS for s in stops)


def _tier_for_risk(risk: dict[str, Any], hard_stop_ids: set[str]) -> str:
    rid = str(risk.get("risk_id") or "")
    rtype = str(risk.get("risk_type") or "")
    sev = str(risk.get("severity") or "INFO").upper()
    evidence = str(risk.get("evidence") or "")

    if rtype == "硬停止" or rid.startswith("R_STOP_") or evidence in hard_stop_ids:
        return "VETO"
    if sev in ("CRITICAL", "HIGH") or rid.startswith("R_STOP"):
        return "VETO" if sev == "CRITICAL" else "HIGH_REVIEW"
    if sev == "MEDIUM":
        return "HIGH_REVIEW"
    return "INFO"


def finalize_risks(
    risks: list[dict[str, Any]],
    hard_stops: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """列表化风险并标注不可抵消分层（C12-2）。"""
    stop_set = set(hard_stops)
    enriched: list[dict[str, Any]] = []
    for raw in risks:
        risk = dict(raw)
        tier = _tier_for_risk(risk, stop_set)
        risk["tier"] = tier
        # VETO / HIGH_REVIEW 明确不可被优点抵消
        risk["offsettable"] = tier not in ("VETO", "HIGH_REVIEW")
        if not risk.get("status"):
            risk["status"] = "OPEN"
        enriched.append(risk)

    enriched.sort(
        key=lambda r: (
            _TIER_RANK.get(str(r.get("tier") or "INFO"), 9),
            str(r.get("risk_id") or ""),
        )
    )

    veto_n = sum(1 for r in enriched if r.get("tier") == "VETO")
    high_n = sum(1 for r in enriched if r.get("tier") == "HIGH_REVIEW")
    policy = {
        "non_offsettable": True,
        "note": "硬停止与高优先级风险不可被增长/毛利等优点评分抵消（C12-2）",
        "tiers": ["VETO", "HIGH_REVIEW", "INFO"],
        "veto_count": veto_n,
        "high_review_count": high_n,
        "hard_stops": list(hard_stops),
        "blocks_compute": hard_stops_block_compute(hard_stops),
    }
    return enriched, policy
