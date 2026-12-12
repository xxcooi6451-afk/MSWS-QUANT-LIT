"""多周期研究验证（次日 / 3 / 5 / 10 交易日）。

窗口仅用于评价研究判断，不把「期限内必须上涨」当作唯一成功标准。
输入为 asof 快照 + 后续交易日快照序列，便于单测与离线回放。
"""
from __future__ import annotations

from typing import Any

HORIZONS = (1, 3, 5, 10)

VERIFY_TARGETS = (
    "THEME_JUDGEMENT",
    "MAINLINE_JUDGEMENT",
    "STOCK_CANDIDATE",
    "RISK_ALERT",
)


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int | None = None) -> int | None:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _pick_future(
    futures: list[dict[str, Any]], horizon: int
) -> dict[str, Any] | None:
    """futures：按交易日顺序的后续快照，index0=次日。"""
    if horizon < 1 or horizon > len(futures):
        return None
    return futures[horizon - 1]


def _heat_persistence_checks(
    asof_theme: dict[str, Any], future_theme: dict[str, Any]
) -> list[dict[str, Any]]:
    checks = []
    heat0 = _f(asof_theme.get("daily_heat_score") or asof_theme.get("heat"))
    heat1 = _f(future_theme.get("daily_heat_score") or future_theme.get("heat"))
    pers0 = _f(asof_theme.get("persistence_score") or asof_theme.get("persistence"))
    pers1 = _f(future_theme.get("persistence_score") or future_theme.get("persistence"))
    if heat0 is not None and heat1 is not None:
        checks.append(
            {
                "name": "heat_persistence",
                "pass": heat1 >= heat0 * 0.6 or heat1 >= 40,
                "asof": heat0,
                "future": heat1,
                "note": "热度是否大致维持",
            }
        )
    if pers0 is not None and pers1 is not None:
        checks.append(
            {
                "name": "persistence_hold",
                "pass": pers1 + 5 >= pers0 * 0.7,
                "asof": pers0,
                "future": pers1,
                "note": "持续强度",
            }
        )
    return checks


def _diffusion_lifecycle_check(
    asof_theme: dict[str, Any], future_theme: dict[str, Any]
) -> list[dict[str, Any]]:
    zt0 = _i(asof_theme.get("zt_count"), 0) or 0
    zt1 = _i(future_theme.get("zt_count"), 0) or 0
    life0 = str(
        (asof_theme.get("mainline") or {}).get("lifecycle")
        or asof_theme.get("lifecycle") or ""
    )
    life1 = str(
        (future_theme.get("mainline") or {}).get("lifecycle")
        or future_theme.get("lifecycle") or ""
    )
    heat1 = _f(future_theme.get("daily_heat_score") or future_theme.get("heat")) or 0
    early_fade = life0.upper() in ("FADE", "ENDED", "DECLINING") and (
        heat1 >= 55 or zt1 >= max(2, zt0)
    )
    return [
        {
            "name": "diffusion",
            "pass": zt1 >= max(1, int(zt0 * 0.5)) if zt0 else zt1 >= 0,
            "asof": zt0,
            "future": zt1,
            "note": "板块扩散/涨停家数",
        },
        {
            "name": "lifecycle_reasonable",
            "pass": not early_fade,
            "asof": life0,
            "future": life1,
            "note": "生命周期判断是否合理",
        },
    ]


def _theme_checks(
    asof_theme: dict[str, Any], future_theme: dict[str, Any]
) -> list[dict[str, Any]]:
    checks = _heat_persistence_checks(asof_theme, future_theme)
    checks.extend(_diffusion_lifecycle_check(asof_theme, future_theme))
    return checks


def verify_theme_judgement(
    asof_theme: dict[str, Any],
    future_theme: dict[str, Any] | None,
    *,
    horizon: int,
) -> dict[str, Any]:
    """题材判断：热度持续、扩散、核心辨识、生命周期合理性。"""
    checks: list[dict[str, Any]] = []
    if future_theme is None:
        return {
            "target": "THEME_JUDGEMENT",
            "horizon": horizon,
            "status": "INCOMPLETE",
            "score": None,
            "checks": [{"name": "snapshot", "pass": False, "note": "缺后续快照"}],
        }

    checks = _theme_checks(asof_theme, future_theme)

    scored = [c for c in checks if "pass" in c]
    hits = [c for c in scored if c["pass"]]
    score = round(len(hits) / len(scored), 4) if scored else None
    return {
        "target": "THEME_JUDGEMENT",
        "horizon": horizon,
        "status": "DONE",
        "score": score,
        "passed": bool(score is not None and score >= 0.5),
        "checks": checks,
    }


def _mainline_checks(
    level0: str,
    level1: str,
    heat1: float,
    pers1: float,
    horizon: int,
    lifecycle0: str,
) -> list[dict[str, Any]]:
    strong_later = heat1 >= 55 and pers1 >= 50
    weak_later = heat1 < 35 and pers1 < 35
    premature = level0 in ("CONFIRMED", "STRENGTHENING") and weak_later and horizon <= 3
    checks = [
        {
            "name": "not_premature",
            "pass": not premature,
            "asof": level0,
            "future": level1,
            "note": "主线确认是否过早",
        }
    ]
    late = level0 in ("POTENTIAL", "") and strong_later and horizon >= 3
    checks.append(
        {
            "name": "not_too_late",
            "pass": not late,
            "asof": level0,
            "future": level1,
            "note": "主线确认是否过晚",
        }
    )
    if level0 == "STRENGTHENING":
        checks.append(
            {
                "name": "strengthen_supported",
                "pass": strong_later or level1 in ("STRENGTHENING", "CONFIRMED"),
                "note": "强化判断后续支持",
            }
        )
    if level0 in ("DECLINING", "ENDED") or lifecycle0 in ("FADE", "ENDED"):
        checks.append(
            {
                "name": "fade_timely",
                "pass": weak_later or level1 in ("DECLINING", "ENDED", "DIVERGING"),
                "note": "分歧/退潮识别",
            }
        )
    if not checks:
        checks.append(
            {
                "name": "level_continuity",
                "pass": True,
                "asof": level0,
                "future": level1,
                "note": "无特殊冲突",
            }
        )
    return checks


def verify_mainline_judgement(
    asof_theme: dict[str, Any],
    future_theme: dict[str, Any] | None,
    *,
    horizon: int,
) -> dict[str, Any]:
    ml0 = (asof_theme.get("mainline") or {}) if isinstance(asof_theme.get("mainline"), dict) else {}
    level0 = str(ml0.get("mainline_level") or asof_theme.get("mainline_level") or "")
    if future_theme is None:
        return {
            "target": "MAINLINE_JUDGEMENT",
            "horizon": horizon,
            "status": "INCOMPLETE",
            "score": None,
            "checks": [{"name": "snapshot", "pass": False, "note": "缺后续快照"}],
        }
    ml1 = (future_theme.get("mainline") or {}) if isinstance(future_theme.get("mainline"), dict) else {}
    level1 = str(ml1.get("mainline_level") or future_theme.get("mainline_level") or "")
    heat1 = _f(future_theme.get("daily_heat_score") or future_theme.get("heat")) or 0
    pers1 = _f(future_theme.get("persistence_score") or future_theme.get("persistence")) or 0

    checks = _mainline_checks(
        level0, level1, heat1, pers1, horizon,
        str(ml0.get("lifecycle") or "").upper(),
    )

    hits = [c for c in checks if c.get("pass")]
    score = round(len(hits) / len(checks), 4) if checks else None
    return {
        "target": "MAINLINE_JUDGEMENT",
        "horizon": horizon,
        "status": "DONE",
        "score": score,
        "passed": bool(score is not None and score >= 0.5),
        "checks": checks,
        "asof_level": level0,
        "future_level": level1,
    }


def _stock_checks(
    candidate: dict[str, Any],
    future_stock: dict[str, Any],
    horizon: int,
    *,
    invalid: bool,
    confirmed: bool,
) -> list[dict[str, Any]]:
    checks = []
    rs0 = _f(candidate.get("relative_strength"))
    rs1 = _f(future_stock.get("relative_strength") or future_stock.get("rs"))
    pct = _f(future_stock.get("pct_chg") or future_stock.get("cum_pct"), 0.0) or 0.0
    if rs0 is not None and rs1 is not None:
        checks.append(
            {
                "name": "relative_strength",
                "pass": rs1 >= rs0 * 0.75 or rs1 >= 50,
                "asof": rs0,
                "future": rs1,
                "note": "相对强度延续",
            }
        )
    checks.append(
        {
            "name": "forward_return_proxy",
            "pass": pct >= -3.0,
            "future_pct": pct,
            "note": "后续相对表现代理（非唯一成败）",
        }
    )
    if str(candidate.get("invalidation_condition") or ""):
        checks.append(
            {
                "name": "invalidation_not_triggered",
                "pass": not invalid,
                "note": "失效条件未触发" if not invalid else "失效条件已触发",
            }
        )
    if str(candidate.get("confirmation_condition") or "") and horizon >= 1:
        checks.append(
            {
                "name": "confirmation_progress",
                "pass": confirmed or pct >= 0,
                "confirmed": confirmed,
                "note": "确认条件进展",
            }
        )
    return checks


def verify_stock_candidate(
    candidate: dict[str, Any],
    future_stock: dict[str, Any] | None,
    *,
    horizon: int,
) -> dict[str, Any]:
    """候选：相对表现 / 确认 / 失效。"""
    if future_stock is None:
        return {
            "target": "STOCK_CANDIDATE",
            "horizon": horizon,
            "status": "INCOMPLETE",
            "score": None,
            "candidate_id": candidate.get("candidate_id"),
            "stock_code": candidate.get("stock_code"),
            "checks": [{"name": "snapshot", "pass": False, "note": "缺个股后续"}],
        }
    invalid = bool(future_stock.get("invalidated") or future_stock.get("structure_break"))
    confirmed = bool(future_stock.get("confirmed") or future_stock.get("condition_met"))
    checks = _stock_checks(
        candidate,
        future_stock,
        horizon,
        invalid=invalid,
        confirmed=confirmed,
    )

    hits = [c for c in checks if c.get("pass")]
    score = round(len(hits) / len(checks), 4) if checks else None
    status_out = str(candidate.get("candidate_status") or "WATCH")
    if invalid:
        status_out = "INVALIDATED"
    elif confirmed:
        status_out = "CONFIRMED_FOR_REVIEW"

    return {
        "target": "STOCK_CANDIDATE",
        "horizon": horizon,
        "status": "DONE",
        "score": score,
        "passed": bool(score is not None and score >= 0.5),
        "checks": checks,
        "candidate_id": candidate.get("candidate_id"),
        "stock_code": candidate.get("stock_code"),
        "candidate_status_eval": status_out,
    }


def verify_risk_alert(
    asof_risk: dict[str, Any] | None,
    future_market: dict[str, Any] | None,
    *,
    horizon: int,
) -> dict[str, Any]:
    """风险预警是否有效：预警后市场是否确实走弱/需降级。"""
    level = str((asof_risk or {}).get("level") or "NORMAL")
    if future_market is None:
        return {
            "target": "RISK_ALERT",
            "horizon": horizon,
            "status": "INCOMPLETE",
            "score": None,
            "checks": [],
        }
    fut_state = str(future_market.get("market_state") or "")
    weak = fut_state in ("RETREAT", "CHAOTIC")
    checks = []
    if level in ("HIGH", "BLOCKED", "ELEVATED"):
        checks.append(
            {
                "name": "alert_validated",
                "pass": weak or fut_state == "OVERHEATED",
                "asof_risk": level,
                "future_state": fut_state,
                "note": "高风险预警后环境是否支持",
            }
        )
    else:
        # 未预警却大退潮 → 漏报
        miss = fut_state == "RETREAT" and horizon <= 3
        checks.append(
            {
                "name": "no_false_calm",
                "pass": not miss,
                "asof_risk": level,
                "future_state": fut_state,
                "note": "是否漏报退潮",
            }
        )
    hits = [c for c in checks if c.get("pass")]
    score = round(len(hits) / len(checks), 4) if checks else 1.0
    return {
        "target": "RISK_ALERT",
        "horizon": horizon,
        "status": "DONE",
        "score": score,
        "passed": bool(score >= 0.5),
        "checks": checks,
    }


def run_multi_horizon_verification(
    *,
    asof: str,
    run_id: str | None = None,
    asof_theme: dict[str, Any] | None = None,
    future_themes: list[dict[str, Any]] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    future_stocks_by_horizon: dict[int, dict[str, dict[str, Any]]] | None = None,
    asof_risk: dict[str, Any] | None = None,
    future_markets: list[dict[str, Any]] | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """对单题材（+可选候选）跑多窗口验证。"""
    future_themes = list(future_themes or [])
    future_markets = list(future_markets or [])
    future_stocks_by_horizon = dict(future_stocks_by_horizon or {})
    asof_theme = asof_theme or {}
    results: list[dict[str, Any]] = []

    for h in horizons:
        ft = _pick_future(future_themes, h)
        fm = _pick_future(future_markets, h)
        results.append(verify_theme_judgement(asof_theme, ft, horizon=h))
        results.append(verify_mainline_judgement(asof_theme, ft, horizon=h))
        results.append(verify_risk_alert(asof_risk, fm, horizon=h))
        stock_map = future_stocks_by_horizon.get(h) or {}
        for cand in candidates or []:
            code = str(cand.get("stock_code") or "")
            results.append(
                verify_stock_candidate(
                    cand, stock_map.get(code), horizon=h
                )
            )

    done = [r for r in results if r.get("status") == "DONE"]
    passed = [r for r in done if r.get("passed")]
    return {
        "asof": asof,
        "run_id": run_id,
        "theme_id": asof_theme.get("theme_id"),
        "theme_name": asof_theme.get("theme_name") or asof_theme.get("label"),
        "horizons": list(horizons),
        "results": results,
        "n_done": len(done),
        "n_passed": len(passed),
        "pass_rate": round(len(passed) / len(done), 4) if done else None,
        "rule_version": "multi-horizon-p3-2026.12",
    }
