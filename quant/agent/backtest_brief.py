"""回测台审计：用可证伪回测标准反过来评价多角色研究，并输出升级清单。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quant.agent.research_data import fmt, load_backtest_brief, load_ui_labels
from quant.agent.roles.verdict import pct, zh_case


def _pick(bucket: dict[str, Any], key: str, **kwargs: Any) -> str:
    text = ""
    if isinstance(bucket, dict):
        text = str(bucket.get(key) or "")
    return fmt(text, **kwargs) if text else ""


def _action_zh(action: str) -> str:
    raw = load_ui_labels().get("action") or {}
    if isinstance(raw, dict) and action in raw:
        return str(raw[action])
    return action or "—"


def _pct(value: Any, digits: int = 2) -> str:
    try:
        if value is None or value == "":
            return "—"
        return pct(float(value), digits=digits)
    except (TypeError, ValueError):
        return "—"


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _params_zh(strategy: str, params: dict[str, Any]) -> str:
    p = dict(params or {})
    if strategy == "dual_ma":
        return f"短{p.get('short', '—')}/长{p.get('long', '—')}"
    if strategy == "breakout":
        return (
            f"高点{p.get('lookback_high', '—')}日/"
            f"低点{p.get('lookback_low', '—')}日/"
            f"量×{p.get('volume_mult', '—')}"
        )
    if strategy == "boll_squeeze":
        return f"N={p.get('period', '—')} k={p.get('k', '—')}"
    if not p:
        return "—"
    bits = [f"{k}={v}" for k, v in p.items() if k != "cash"]
    return "、".join(bits) or "—"


def _hyp(report: Any) -> dict[str, Any]:
    hyp = dict(getattr(report, "hypothesis", None) or {})
    if hyp:
        return hyp
    syn = dict(getattr(report, "synthesis", None) or {})
    return dict(syn.get("hypothesis") or {})


def _conflicts(report: Any) -> list[str]:
    syn = dict(getattr(report, "synthesis", None) or {})
    raw = syn.get("conflicts") or getattr(report, "conflicts", None) or []
    out: list[str] = []
    for item in raw or []:
        if isinstance(item, dict):
            out.append(str(item.get("name") or item.get("id") or item))
        else:
            out.append(str(item))
    return [x for x in out if x]


def _dq_gaps(report: Any) -> list[str]:
    dq = dict(getattr(report, "data_quality", None) or {})
    gaps: list[str] = []
    for key in ("bars", "fundamentals", "news", "macro", "factors"):
        row = dq.get(key) or {}
        st = str(row.get("status") or "")
        if st and st != "ok":
            gaps.append(f"{key}:{st}")
    return gaps


def _role_signals(report: Any, role: str) -> list[str]:
    out: list[str] = []
    for a in getattr(report, "analyst_reports", None) or []:
        if getattr(a, "role", "") != role:
            continue
        out.extend(str(s) for s in (getattr(a, "signals", None) or []) if s)
    return out


def _identity_engine_ok(case_type: str, strategy: str) -> bool:
    if not strategy:
        return False
    if case_type == "event":
        return strategy == "breakout"
    if case_type == "mean_revert":
        return strategy == "boll_squeeze"
    if case_type == "risk_off":
        return False
    if case_type in ("theme_beta", "trend", ""):
        return strategy in ("dual_ma", "breakout")
    return bool(strategy)


def _dim(
    dim_zh: dict[str, Any], dim_id: str, ok: bool, detail: str, weight: float,
) -> dict[str, Any]:
    return {
        "id": dim_id,
        "label": str(dim_zh.get(dim_id) or dim_id),
        "ok": bool(ok),
        "score": 1.0 if ok else 0.0,
        "weight": weight,
        "detail": detail,
    }


def _hypothesis_dim(
    data: dict[str, Any],
    ctx: dict[str, Any],
    hyp: dict[str, Any],
    playbook: dict[str, Any],
    horizon: int,
) -> dict[str, Any]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}
    metric = str(hyp.get("metric") or "").strip()
    kill = str(hyp.get("kill") or playbook.get("kill_criteria") or "").strip()
    hyp_h = hyp.get("horizon_days")
    try:
        hyp_horizon = int(hyp_h) if hyp_h not in (None, "") else horizon
    except (TypeError, ValueError):
        hyp_horizon = horizon

    if not metric:
        return _dim(dim_zh, "hypothesis", False, _pick(
            fail_m, "hypothesis_missing_metric", **ctx,
        ), 1.2)
    if not kill:
        return _dim(dim_zh, "hypothesis", False, _pick(
            fail_m, "hypothesis_missing_kill", **ctx,
        ), 1.2)
    if not hyp_horizon:
        return _dim(dim_zh, "hypothesis", False, _pick(
            fail_m, "hypothesis_missing_horizon", **ctx,
        ), 1.2)
    return _dim(dim_zh, "hypothesis", True, _pick(pass_m, "hypothesis", **ctx), 1.2)


def _identity_dim(
    data: dict[str, Any], ctx: dict[str, Any], case_type: str, strategy: str,
) -> dict[str, Any]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}

    if not case_type or case_type == "risk_off" and not strategy:
        if not case_type:
            return _dim(dim_zh, "identity_engine", False, _pick(
                fail_m, "identity_missing", **ctx,
            ), 1.3)
        return _dim(dim_zh, "identity_engine", False, _pick(
            fail_m, "identity_engine_mismatch", **ctx,
        ), 1.3)
    if _identity_engine_ok(case_type, strategy):
        return _dim(dim_zh, "identity_engine", True, _pick(
            pass_m, "identity_engine", **ctx,
        ), 1.3)
    return _dim(dim_zh, "identity_engine", False, _pick(
        fail_m, "identity_engine_mismatch", **ctx,
    ), 1.3)


def _horizon_dim(
    data: dict[str, Any],
    ctx: dict[str, Any],
    strategy: str,
    action: str,
    horizon: int,
) -> dict[str, Any]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}

    # 短窗 + breakout 视为已过门禁；仅 dual_ma+短窗仍记失败
    horizon_ok = not (horizon and horizon <= 2 and strategy == "dual_ma")
    if action == "veto":
        horizon_ok = True
    return _dim(dim_zh, "horizon_scale", horizon_ok, _pick(
        pass_m if horizon_ok else fail_m, "horizon_scale", **ctx,
    ), 1.4)


def _envelope_dim(
    data: dict[str, Any],
    ctx: dict[str, Any],
    action: str,
    playbook: dict[str, Any],
    pos_f: float | None,
    vol_f: float | None,
) -> dict[str, Any]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}
    if action == "veto":
        return _dim(dim_zh, "envelope", False, _pick(
            fail_m, "envelope_veto", **ctx,
        ), 1.1)
    if action == "watch" and (
        playbook.get("research_scale", {}).get("envelope_floor_hit")
        or (pos_f is not None and pos_f <= 0)
    ):
        # 已落到观察：信封问题已收口
        return _dim(dim_zh, "envelope", True, _pick(pass_m, "envelope", **ctx), 1.1)
    if pos_f is not None and pos_f <= 0.02 and (vol_f or 0) >= 0.5:
        return _dim(dim_zh, "envelope", False, _pick(
            fail_m, "envelope_too_small", **ctx,
        ), 1.1)
    if pos_f is not None and pos_f <= 0:
        return _dim(dim_zh, "envelope", False, _pick(
            fail_m, "envelope_veto", **ctx,
        ), 1.1)
    return _dim(dim_zh, "envelope", True, _pick(pass_m, "envelope", **ctx), 1.1)


def _t1_dim(
    data: dict[str, Any],
    ctx: dict[str, Any],
    playbook: dict[str, Any],
    horizon: int,
    strategy: str,
    action: str,
) -> dict[str, Any]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}
    t1_ops = (
        (playbook.get("execution") or {}).get("t1_ops")
        if isinstance(playbook.get("execution"), dict)
        else None
    )
    has_t1 = bool(t1_ops) or horizon <= 2
    # 短窗突破 + 声明 t1/auction 腿 → 缺口已声明；仍用 dual_ma 才失败
    try:
        # config meta 可能挂在 playbook 旁路；审计侧从 ctx 无法直接取时宽松判定
        meta = dict(playbook.get("_bt_meta") or {})
    except Exception:
        meta = {}
    primary_acc = str(meta.get("primary_acceptance") or "")
    t1_ok = not (has_t1 and strategy == "dual_ma" and horizon <= 2)
    if strategy == "breakout" and horizon <= 2:
        t1_ok = True
    if primary_acc == "t1_replay":
        t1_ok = True
    if action == "veto":
        t1_ok = True
    return _dim(dim_zh, "t1_gap", t1_ok, _pick(
        pass_m if t1_ok else fail_m, "t1_gap", **ctx,
    ), 1.0)


def _score_dims(
    *,
    data: dict[str, Any],
    ctx: dict[str, Any],
    hyp: dict[str, Any],
    case_type: str,
    strategy: str,
    action: str,
    horizon: int,
    pos_f: float | None,
    vol_f: float | None,
    factors: dict[str, float],
    conflicts: list[str],
    dq_gaps: list[str],
    recommendation: str,
    confidence: float,
    playbook: dict[str, Any],
) -> list[dict[str, Any]]:
    dim_zh = data.get("dim_zh") or {}
    pass_m = data.get("dim_pass") or {}
    fail_m = data.get("dim_fail") or {}
    dims = [
        _hypothesis_dim(data, ctx, hyp, playbook, horizon),
        _identity_dim(data, ctx, case_type, strategy),
        _horizon_dim(data, ctx, strategy, action, horizon),
        _envelope_dim(data, ctx, action, playbook, pos_f, vol_f),
    ]

    def add(dim_id: str, ok: bool, detail: str, weight: float = 1.0) -> None:
        dims.append(_dim(dim_zh, dim_id, ok, detail, weight))

    # 冲突已绑定到 watch/veto → 视为收口
    if conflicts and action not in ("watch", "veto"):
        add(
            "conflict",
            False,
            _pick(fail_m, "conflict_open", **ctx),
            1.2,
        )
    else:
        add("conflict", True, _pick(pass_m, "conflict", **ctx), 1.2)

    strong = recommendation in ("positive", "buy", "enter")
    if dq_gaps and (strong or confidence >= 0.65):
        add("evidence", False, _pick(fail_m, "evidence_gap", **ctx), 1.0)
    else:
        add("evidence", True, _pick(pass_m, "evidence", **ctx), 1.0)

    if factors:
        add("factor_legit", True, _pick(pass_m, "factor_filter", **ctx), 0.7)
    else:
        add("factor_legit", True, _pick(pass_m, "factor_legit", **ctx), 0.7)

    dims.append(_t1_dim(data, ctx, playbook, horizon, strategy, action))
    return dims


def _weighted_score(dims: list[dict[str, Any]]) -> float:
    wsum = sum(float(d.get("weight") or 1) for d in dims) or 1.0
    return (
        sum(float(d.get("weight") or 1) * float(d.get("score") or 0) for d in dims)
        / wsum
    )


def _hard_failures(dims: list[dict[str, Any]]) -> set[str]:
    return {
        d["id"]
        for d in dims
        if not d.get("ok")
        and d["id"] in ("hypothesis", "identity_engine", "horizon_scale", "conflict")
    }


def _grade(dims: list[dict[str, Any]], *, action: str, strategy: str) -> str:
    if action == "veto" or not strategy:
        return "F"
    score = _weighted_score(dims)
    hard = _hard_failures(dims)
    if hard & {"horizon_scale", "identity_engine"} and score < 0.75:
        return "C" if strategy else "F"
    if score >= 0.85 and not hard:
        return "A"
    if score >= 0.62:
        return "B"
    if score >= 0.4:
        return "C"
    return "F"


def _readiness(grade: str) -> str:
    if grade == "A":
        return "ready"
    if grade in ("B", "C"):
        return "conditional"
    return "blocked"


def _upgrade_keys(failed: set[str], case_type: str) -> list[str]:
    keys: list[str] = []
    if "hypothesis" in failed:
        keys += ["add_metric", "kill_executable"]
    if "horizon_scale" in failed or "t1_gap" in failed:
        keys += ["horizon_engine_gate", "t1_replay_track"]
    if case_type == "theme_beta":
        keys.append("theme_three_legs")
    if "conflict" in failed:
        keys.append("conflict_bind")
    if "evidence" in failed:
        keys.append("dq_to_scale")
    if "envelope" in failed:
        keys.append("envelope_floor")
    if case_type == "event":
        keys.append("event_sample_cut")
    keys.append("factor_filter_only")
    return keys


def _upgrade_item(key: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": key,
        "priority": int(row.get("priority") or 9),
        "owner": str(row.get("owner") or ""),
        "title": str(row.get("title") or key),
        "body": str(row.get("body") or ""),
    }


def _pick_upgrades(
    data: dict[str, Any],
    dims: list[dict[str, Any]],
    *,
    case_type: str,
    horizon: int,
    strategy: str,
) -> list[dict[str, Any]]:
    del horizon, strategy
    catalog = data.get("upgrade") or {}
    failed = {d["id"] for d in dims if not d.get("ok")}
    keys = _upgrade_keys(failed, case_type)
    # 去重保序
    seen: set[str] = set()
    ordered: list[str] = []
    for k in keys:
        if k in catalog and k not in seen:
            seen.add(k)
            ordered.append(k)
    items = [_upgrade_item(k, dict(catalog[k] or {})) for k in ordered]
    items.sort(key=lambda x: (x["priority"], x["id"]))
    return items[:6]


@dataclass(frozen=True)
class _BriefInput:
    hyp: dict[str, Any]
    strategy: str
    params: dict[str, Any]
    factors: dict[str, float]
    risk: dict[str, Any]
    action: str
    case_type: str
    horizon: int
    pos_f: float | None
    vol_f: float | None
    dd_f: float | None
    stop_f: float | None
    conflicts: list[str]
    dq_gaps: list[str]
    recommendation: str
    confidence: float
    kill: str
    strategy_zh: str
    ctx: dict[str, Any]


def _config_context(
    data, config, strategy, params, factors, action, case_type, horizon,
    pos_f, vol_f, dd_f, stop_f,
) -> dict[str, Any]:
    strategy_map = data.get("strategy_zh") or {}
    strategy_zh = str(
        strategy_map.get(strategy) or strategy or strategy_map.get("") or "无执行引擎"
    )
    return {
        "strategy_zh": strategy_zh,
        "params_zh": _params_zh(strategy, params),
        "case_zh": zh_case(case_type) if case_type else "未标定",
        "action_zh": _action_zh(action),
        "factors_zh": "、".join(factors.keys()) if factors else "无",
        "pos_zh": _pct(pos_f, 2),
        "stop_zh": _pct(stop_f, 2),
        "vol_zh": _pct(vol_f, 1) if vol_f is not None else "—",
        "dd_zh": _pct(dd_f, 1) if dd_f is not None else "—",
        "horizon": str(horizon or "—"),
        "bench_zh": str(getattr(config, "benchmark", "") or "市场"),
    }


def _report_context(report, hyp, kill, conflicts, dq_gaps):
    return {
        "signals_zh": "、".join(_role_signals(report, "market")) or "无",
        "conflicts_zh": "、".join(conflicts) if conflicts else "无",
        "dq_gaps_zh": "、".join(dq_gaps) if dq_gaps else "无",
        "kill": kill,
        "metric": str(hyp.get("metric") or "—"),
    }


def _brief_input(
    data: dict[str, Any], config: Any, report: Any, playbook: dict[str, Any],
) -> _BriefInput:
    case = dict(getattr(report, "case", None) or {})
    hyp = _hyp(report)
    strategy = str(getattr(config, "strategy_type", "") or "")
    params = dict(getattr(config, "strategy_params", None) or {})
    factors = dict(getattr(config, "factor_weights", None) or {})
    risk = dict(getattr(config, "risk_constraints", None) or {})
    action = str(playbook.get("action") or risk.get("action") or "")
    case_type = str(getattr(config, "case_type", "") or case.get("case_type") or "")
    horizon = int(getattr(config, "holding_horizon", 0) or hyp.get("horizon_days") or 0)
    pos_f = _f(risk.get("max_position_pct"))
    vol_f = _f(risk.get("annual_volatility"))
    dd_f = _f(risk.get("max_drawdown"))
    stop_f = _f(risk.get("stop_loss_pct"))
    conflicts = _conflicts(report)
    dq_gaps = _dq_gaps(report)
    recommendation = str(getattr(report, "recommendation", "") or "")
    try:
        confidence = float(getattr(report, "confidence", 0) or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    kill = str(
        getattr(config, "invalidation", "")
        or hyp.get("kill")
        or playbook.get("kill_criteria")
        or case.get("kill_criteria")
        or ""
    )
    ctx = _config_context(
        data, config, strategy, params, factors, action, case_type, horizon,
        pos_f, vol_f, dd_f, stop_f,
    )
    ctx.update(_report_context(report, hyp, kill, conflicts, dq_gaps))
    strategy_zh = ctx["strategy_zh"]
    return _BriefInput(
        hyp, strategy, params, factors, risk, action, case_type, horizon,
        pos_f, vol_f, dd_f, stop_f, conflicts, dq_gaps, recommendation,
        confidence, kill, strategy_zh, ctx,
    )


def _brief_export(config: Any, parts: _BriefInput) -> dict[str, Any]:
    return {
        "strategy_type": parts.strategy,
        "strategy_params": parts.params,
        "factor_weights": parts.factors,
        "risk_constraints": {
            "max_position_pct": parts.risk.get("max_position_pct"),
            "stop_loss_pct": parts.risk.get("stop_loss_pct"),
            "holding_horizon_days": parts.horizon,
        },
        "holding_horizon": parts.horizon,
        "entry_condition": str(getattr(config, "entry_condition", "") or ""),
        "invalidation": parts.kill,
        "benchmark": str(getattr(config, "benchmark", "") or ""),
        "case_type": parts.case_type,
    }


def _is_executable(
    parts: _BriefInput, playbook: dict[str, Any], readiness: str,
) -> bool:
    return (
        bool(parts.strategy)
        and parts.action not in ("veto", "watch")
        and readiness != "blocked"
        and not bool((playbook.get("_bt_meta") or {}).get("observe_only"))
    )


def _legacy_fields(
    parts: _BriefInput,
    dims: list[dict[str, Any]],
    upgrades: list[dict[str, Any]],
    grade: str,
    grade_zh: str,
    verdict: str,
) -> dict[str, Any]:
    return {
        "fit": grade,
        "fit_zh": grade_zh,
        "summary": verdict,
        "judgment": verdict,
        "evidence": "；".join(d["detail"] for d in dims[:4]),
        "angle": "；".join(u["title"] for u in upgrades[:3]),
        "invalidation": parts.kill or "—",
        "layers": [
            {"id": d["id"], "title": d["label"], "body": d["detail"]} for d in dims
        ],
    }


def _brief_metrics(
    parts: _BriefInput, grade: str, grade_zh: str, score: float,
) -> list[dict[str, str]]:
    return [
        {
            "id": "grade",
            "label": "台审计等级",
            "value": f"{grade} · {grade_zh}",
            "hint": "",
        },
        {"id": "score", "label": "就绪分", "value": f"{score:.0%}", "hint": ""},
        {"id": "strategy", "label": "引擎", "value": parts.strategy_zh, "hint": ""},
        {
            "id": "horizon",
            "label": "持有窗",
            "value": f"{parts.horizon or '—'}日",
            "hint": "",
        },
        {
            "id": "position",
            "label": "仓位上限",
            "value": parts.ctx["pos_zh"],
            "hint": "",
        },
        {
            "id": "metric",
            "label": "假设指标",
            "value": parts.ctx["metric"],
            "hint": "",
        },
    ]


def build_backtest_brief(
    config: Any,
    *,
    report: Any | None = None,
    playbook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成「回测台→研究」审计：打分卡 + 缺口 + 升级清单。"""
    data = load_backtest_brief()
    playbook = dict(playbook or {})
    parts = _brief_input(data, config, report, playbook)
    hyp, strategy, factors = parts.hyp, parts.strategy, parts.factors
    action, case_type, horizon = parts.action, parts.case_type, parts.horizon
    pos_f, vol_f = parts.pos_f, parts.vol_f
    conflicts, dq_gaps = parts.conflicts, parts.dq_gaps
    recommendation, confidence = parts.recommendation, parts.confidence
    kill, strategy_zh, ctx = parts.kill, parts.strategy_zh, parts.ctx

    dims = _score_dims(
        data=data,
        ctx=ctx,
        hyp={**hyp, "kill": kill or hyp.get("kill")},
        case_type=case_type,
        strategy=strategy,
        action=action,
        horizon=horizon,
        pos_f=pos_f,
        vol_f=vol_f,
        factors=factors,
        conflicts=conflicts,
        dq_gaps=dq_gaps,
        recommendation=recommendation,
        confidence=confidence,
        playbook=playbook,
    )
    grade = _grade(dims, action=action, strategy=strategy)
    readiness = _readiness(grade)
    grade_zh = str((data.get("grade_zh") or {}).get(grade) or grade)
    readiness_zh = str((data.get("readiness_zh") or {}).get(readiness) or readiness)
    verdict = _pick(data.get("verdict") or {}, grade, **ctx)
    upgrades = _pick_upgrades(
        data,
        dims,
        case_type=case_type,
        horizon=horizon,
        strategy=strategy,
    )
    findings = [d for d in dims if not d.get("ok")]
    strengths = [d for d in dims if d.get("ok")]

    score = round(_weighted_score(dims), 3)

    export = _brief_export(config, parts)

    return {
        "mode": "research_audit",
        "grade": grade,
        "grade_zh": grade_zh,
        "readiness": readiness,
        "readiness_zh": readiness_zh,
        "score": score,
        "verdict": verdict,
        "strategy_zh": strategy_zh,
        "dims": dims,
        "findings": findings,
        "strengths": strengths,
        "upgrades": upgrades,
        "export": export,
        "machine_hint": str(data.get("machine_hint") or ""),
        "executable": _is_executable(parts, playbook, readiness),
        # 兼容旧字段，避免前端半残
        **_legacy_fields(parts, dims, upgrades, grade, grade_zh, verdict),
        "metrics": _brief_metrics(parts, grade, grade_zh, score),
        "caveats": [u["title"] + "：" + u["body"] for u in upgrades[:3]],
    }


__all__ = ["build_backtest_brief"]
