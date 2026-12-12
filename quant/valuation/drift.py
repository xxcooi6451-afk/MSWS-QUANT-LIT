"""估值/参数漂移与失效监控（C12-3）。

对比两次 run 或预测修订，输出可复核的 diff 摘要；不自动改参、不改结论。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _primary_equity(run: dict[str, Any] | None) -> float | None:
    if not run:
        return None
    cv = (run.get("cross_validation") or {}).get("primary") or {}
    v = _f(cv.get("equity_value"))
    if v is not None:
        return v
    pe = ((run.get("valuations") or {}).get("PE") or {}).get("scenarios") or {}
    return _f((pe.get("base") or {}).get("equity_value"))


def _base_scenario(fc: dict[str, Any] | None) -> dict[str, Any]:
    return ((fc or {}).get("scenarios") or {}).get("base") or {}


def compare_runs(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    equity_warn_pct: float = 0.15,
) -> dict[str, Any]:
    """两次 run 权益/哈希漂移摘要。"""
    b_eq = _primary_equity(before)
    a_eq = _primary_equity(after)
    delta = None
    pct = None
    if b_eq is not None and a_eq is not None:
        delta = a_eq - b_eq
        if b_eq != 0:
            pct = delta / abs(b_eq)

    b_ver = (before or {}).get("versions") or {}
    a_ver = (after or {}).get("versions") or {}
    flags: list[str] = []
    if (b_ver.get("parameter_hash") or "") != (a_ver.get("parameter_hash") or ""):
        flags.append("PARAMETER_HASH_CHANGED")
    if (b_ver.get("input_hash") or "") != (a_ver.get("input_hash") or ""):
        flags.append("INPUT_HASH_CHANGED")
    if pct is not None and abs(pct) >= equity_warn_pct:
        flags.append("EQUITY_DRIFT")

    return {
        "status": "WARN" if flags else "OK",
        "before_run_id": (before or {}).get("run_id"),
        "after_run_id": (after or {}).get("run_id"),
        "before_equity": b_eq,
        "after_equity": a_eq,
        "equity_delta": delta,
        "equity_delta_pct": pct,
        "parameter_hash_before": b_ver.get("parameter_hash"),
        "parameter_hash_after": a_ver.get("parameter_hash"),
        "flags": flags,
        "note": "漂移仅提示复核，不自动改结论",
    }


def _np_revision(
    old_sc: dict[str, Any], new_sc: dict[str, Any], warn_pct: float
) -> tuple[list[str], dict[str, Any], dict[str, Any], bool]:
    old_np = _f(old_sc.get("np") or old_sc.get("net_profit"))
    new_np = _f(new_sc.get("np") or new_sc.get("net_profit"))
    flags: list[str] = []
    details: dict[str, Any] = {}
    np_meta: dict[str, Any] = {}
    np_missing = old_np is None or new_np is None or old_np == 0
    if not np_missing:
        pct = (new_np - old_np) / abs(old_np)
        details["np"] = {"old": old_np, "new": new_np, "delta_pct": pct}
        np_meta = {"old_base_np": old_np, "new_base_np": new_np, "delta_pct": pct}
        if pct <= -warn_pct:
            flags.append("FORECAST_DOWNGRADE")
        elif pct >= warn_pct:
            flags.append("FORECAST_UPGRADE")
    return flags, details, np_meta, np_missing


def _margin_revision(
    old_sc: dict[str, Any], new_sc: dict[str, Any], warn_pp: float
) -> tuple[list[str], dict[str, Any]]:
    old_gm = _f(
        old_sc.get("gross_margin") or old_sc.get("gm") or old_sc.get("gross_margin_pct")
    )
    new_gm = _f(
        new_sc.get("gross_margin") or new_sc.get("gm") or new_sc.get("gross_margin_pct")
    )
    if old_gm is None or new_gm is None:
        return [], {}
    old = old_gm * 100 if abs(old_gm) <= 1.5 else old_gm
    new = new_gm * 100 if abs(new_gm) <= 1.5 else new_gm
    gm_pp = new - old
    details = {"gross_margin": {"old": old, "new": new, "delta_pp": gm_pp}}
    flags = ["GROSS_MARGIN_DETERIORATION"] if gm_pp <= -warn_pp else []
    return flags, details


def _revenue_revision(
    old_sc: dict[str, Any], new_sc: dict[str, Any], warn_pct: float
) -> tuple[list[str], dict[str, Any]]:
    old_rev = _f(old_sc.get("revenue") or old_sc.get("sales") or old_sc.get("income"))
    new_rev = _f(new_sc.get("revenue") or new_sc.get("sales") or new_sc.get("income"))
    if old_rev is None or new_rev is None or old_rev == 0:
        return [], {}
    pct = (new_rev - old_rev) / abs(old_rev)
    details = {"revenue": {"old": old_rev, "new": new_rev, "delta_pct": pct}}
    flags = ["REVENUE_DOWNGRADE"] if pct <= -warn_pct else []
    return flags, details


def compare_forecast_revisions(
    old_forecast: dict[str, Any] | None,
    new_forecast: dict[str, Any] | None,
    *,
    np_warn_pct: float = 0.10,
    gm_warn_pp: float = 3.0,
    rev_warn_pct: float = 0.10,
) -> dict[str, Any]:
    """预测下调/上修 + 毛利/收入恶化监控（C12-3）。"""
    old_sc = _base_scenario(old_forecast)
    new_sc = _base_scenario(new_forecast)
    flags, np_details, np_meta, np_missing = _np_revision(
        old_sc, new_sc, np_warn_pct
    )
    gm_flags, gm_details = _margin_revision(old_sc, new_sc, gm_warn_pp)
    rev_flags, rev_details = _revenue_revision(old_sc, new_sc, rev_warn_pct)
    flags.extend(gm_flags)
    flags.extend(rev_flags)
    details = {**np_details, **gm_details, **rev_details}

    if np_missing and not flags:
        return {
            "status": "N/A",
            "reason": "缺预测 base.np",
            "flags": [],
            "details": details,
        }
    if np_missing and flags:
        return {
            "status": "WARN",
            "reason": "缺预测 base.np（仍检出毛利/收入信号）",
            "flags": flags,
            "details": details,
        }
    return {
        "status": "WARN" if flags else "OK",
        "flags": flags,
        "details": details,
        **np_meta,
    }


def _quality_status_value(run: dict[str, Any] | None) -> str:
    quality = (run or {}).get("financial_quality") or (run or {}).get("data_quality") or {}
    return str(quality.get("status") or "")


def _pit_status_value(run: dict[str, Any] | None) -> str:
    return str(((run or {}).get("inputs") or {}).get("pit_status") or "")


def _quality_status_flags(
    before: dict[str, Any] | None, after: dict[str, Any] | None
) -> list[str]:
    b_status = _quality_status_value(before)
    a_status = _quality_status_value(after)
    if not b_status or not a_status or b_status == a_status:
        return []
    flags = [f"QUALITY_{b_status}_TO_{a_status}"]
    if a_status in ("HOLD", "REJECT", "FAIL") and b_status in ("PASS", "WARN", "OK"):
        flags.append("QUALITY_DETERIORATION")
    return flags


def _pit_status_flags(
    before: dict[str, Any] | None, after: dict[str, Any] | None
) -> list[str]:
    b_pit = _pit_status_value(before)
    a_pit = _pit_status_value(after)
    if not b_pit or not a_pit or b_pit == a_pit:
        return []
    flags = ["PIT_STATUS_CHANGED"]
    if a_pit in ("PIT_INCOMPLETE", "FAIL") and b_pit == "OK":
        flags.append("PIT_DETERIORATION")
    return flags


def compare_quality_shift(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any]:
    """财务质量/PIT/硬停止变化。"""
    flags = _quality_status_flags(before, after)
    flags.extend(_pit_status_flags(before, after))
    b_status = _quality_status_value(before)
    a_status = _quality_status_value(after)

    b_pit = _pit_status_value(before)
    a_pit = _pit_status_value(after)

    b_stops = set((before or {}).get("hard_stops") or [])
    a_stops = set((after or {}).get("hard_stops") or [])
    new_stops = sorted(a_stops - b_stops)
    if new_stops:
        flags.append("NEW_HARD_STOPS")

    return {
        "status": "WARN" if flags else "OK",
        "flags": flags,
        "quality_before": b_status or None,
        "quality_after": a_status or None,
        "pit_before": b_pit or None,
        "pit_after": a_pit or None,
        "new_hard_stops": new_stops,
    }


def build_invalidation_monitor(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    equity_warn_pct: float = 0.15,
    np_warn_pct: float = 0.10,
) -> dict[str, Any]:
    """C12-3：重跑失效监控总包（权益 + 预测 + 质量）。"""
    run_drift = compare_runs(before, after, equity_warn_pct=equity_warn_pct)
    fc = compare_forecast_revisions(
        (before or {}).get("forecast"),
        (after or {}).get("forecast"),
        np_warn_pct=np_warn_pct,
    )
    quality = compare_quality_shift(before, after)

    flags: list[str] = []
    for block in (run_drift, fc, quality):
        flags.extend(list(block.get("flags") or []))
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            uniq.append(f)

    invalidation_triggers = [
        f
        for f in uniq
        if f
        in (
            "FORECAST_DOWNGRADE",
            "GROSS_MARGIN_DETERIORATION",
            "REVENUE_DOWNGRADE",
            "QUALITY_DETERIORATION",
            "PIT_DETERIORATION",
            "NEW_HARD_STOPS",
            "EQUITY_DRIFT",
        )
    ]

    status = "OK"
    if any(b.get("status") == "WARN" for b in (run_drift, fc, quality)) or invalidation_triggers:
        status = "WARN"
    if not before:
        status = "N/A"

    return {
        "status": status,
        "before_run_id": (before or {}).get("run_id"),
        "after_run_id": (after or {}).get("run_id"),
        "symbol_before": (before or {}).get("symbol"),
        "symbol_after": (after or {}).get("symbol"),
        "run_drift": run_drift,
        "forecast_revision": fc,
        "quality_shift": quality,
        "flags": uniq,
        "invalidation_triggers": invalidation_triggers,
        "note": "失效监控仅提示人工复核；不可用评分抵消；不自动改结论或参数",
        "rule_version": "invalidation-monitor-c12-3-2026.12",
    }


def attach_invalidation_monitor(
    result: dict[str, Any],
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """把监控挂到当前 run；previous 为空则 N/A。"""
    mon = build_invalidation_monitor(previous, result)
    result["invalidation_monitor"] = mon
    if mon.get("status") == "WARN":
        risks = list(result.get("risks") or [])
        risks.append(
            {
                "risk_id": "R_INVALIDATION_MONITOR",
                "risk_type": "重跑失效监控",
                "severity": "HIGH" if mon.get("invalidation_triggers") else "MEDIUM",
                "evidence": "；".join(mon.get("invalidation_triggers") or mon.get("flags") or [])
                or "漂移 WARN",
                "non_offsettable": True,
            }
        )
        result["risks"] = risks
    return result
