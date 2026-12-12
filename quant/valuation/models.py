"""估值模型（PE / PB / 股息率反推 / 基础 DCF / 反向估值）。"""
from __future__ import annotations

from typing import Any


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        x = float(v)
        if x != x:  # NaN
            return default
    except (TypeError, ValueError):
        return default
    return x


def classify_company(metrics: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    """规则初筛：委托三维画像（C7-1），保留 primary 兼容字段。"""
    from .profile import build_company_profile

    # 兼容旧调用方：若仅关心 primary/tags
    return build_company_profile(metrics, rules)


def _extract_base_metrics(
    metrics: dict[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """提取基础指标。"""
    eps = _f(metrics.get("eps"))
    pe = _f(metrics.get("pe_ratio"))
    close = _f(metrics.get("close"))
    return eps, pe, close


# C5-2：EPS 字段仅作校验/回退；优先级见此表（有净利润绝不覆盖）
_P1_SOURCE_PRIORITY = (
    "np_parent",  # 利润表归母净利润
    "eps_x_shares",  # 校验/回退：EPS×股本
    "mcap_div_pe",  # 末位回退：市值/PE
)


def _derive_np_parent(
    eps: float | None, pe: float | None, close: float | None, metrics: dict[str, Any]
) -> tuple[float | None, str]:
    """推导归母净利润 (P1)；有净利润时不用 EPS 覆盖（C5-2）。"""
    np_parent = _f(metrics.get("np_parent"))
    if np_parent is not None:
        return np_parent, "np_parent"
    if eps is not None and _f(metrics.get("shares")):
        return eps * float(metrics["shares"]), "eps_x_shares"
    if pe and pe > 0 and close and close > 0 and _f(metrics.get("shares")):
        mcap = close * float(metrics["shares"])
        return mcap / pe, "mcap_div_pe"
    return None, ""


def _derive_np_adj(metrics: dict[str, Any], np_parent: float | None) -> float | None:
    """真实扣非净利润 (P2)；缺失时返回 None，禁止用 P1 伪装。"""
    del np_parent  # 显式不回退
    return _f(metrics.get("np_adj"))


def _apply_adjustments(
    np_adj: float | None, metrics: dict[str, Any]
) -> tuple[float | None, list[dict[str, Any]], str]:
    """应用确认的调整项 (P3)。"""
    from .ledger import apply_confirmed_adjustments

    p3, applied, adj_note = apply_confirmed_adjustments(
        np_adj,
        metrics.get("adjustment_ledger"),
        report_date=str(metrics.get("report_date") or "")[:10] or None,
    )
    return p3, applied, adj_note


def _determine_p4_p5(
    p3: float | None,
    company_type: str,
    cycle_mid: float | None,
    annual: list[dict[str, Any]],
    note_bits: list[str],
) -> tuple[float | None, float | None, list[str]]:
    """确定 P4 和 P5。"""
    p4 = p3
    p5 = None

    if "周期" in company_type:
        p5 = cycle_mid if cycle_mid is not None else p3
        if p5 is not None:
            p4 = p5
            note_bits.append(
                f"周期中枢取近 {len(annual) or '—'} 个年报扣非/归母中位数"
            )
    elif cycle_mid is not None and len(annual) >= 3 and "成长" not in company_type:
        # 稳定成熟：用多年中枢作 P4，保留 P3 为当期调整后
        p4 = cycle_mid
        note_bits.append(f"稳定型 P4 取近 {len(annual)} 年年报中枢")
    elif "成长" in company_type:
        note_bits.append("成长型以当期 P3 为 P4，不做历史平均抹平")

    return p4, p5, note_bits


def _build_warnings(
    status: str, p3: float | None, p4: float | None
) -> list[str]:
    """构建警告信息。"""
    warn: list[str] = []
    if "PASS" not in status:
        warn.append("E001:关键利润缺失，相关PE模型将阻断")
    if p3 is not None and p3 <= 0 and p4 is not None and p4 > 0:
        warn.append("当期 P3≤0，但 P4 使用历史年报中枢>0；PE 仅作交叉参考")
    return warn


def normalize_profit(metrics: dict[str, Any]) -> dict[str, Any]:
    """P1-P4 并列；P2 缺失不伪装；P3 仅合并 CONFIRMED；非周期无 P5。"""
    eps, pe, close = _extract_base_metrics(metrics)
    np_parent, p1_source = _derive_np_parent(eps, pe, close, metrics)
    np_adj = _derive_np_adj(metrics, np_parent)
    p2_proxy = np_parent if np_adj is None and np_parent is not None else None
    note_bits = ["禁止单季度×4"]
    warn: list[str] = []
    if np_adj is None and np_parent is not None:
        note_bits.append("DATA_MISSING:P2；P3/P4 暂用 p2_proxy(=P1)，P2_deducted 保持空")
        warn.append("DATA_MISSING:P2 扣非归母缺失")
    if p1_source == "eps_x_shares":
        note_bits.append("P1 由 EPS×股本回退（无利润表净利润）")
    elif p1_source == "mcap_div_pe":
        note_bits.append("P1 由 市值/PE 末位回退")

    # P3 优先真实 P2；缺失时仅用显式 p2_proxy，不把代理写入 P2
    p3_base = np_adj if np_adj is not None else p2_proxy
    p3, applied, adj_note = _apply_adjustments(p3_base, metrics)
    note_bits.insert(0, adj_note)

    company_type = str(metrics.get("company_type") or "")
    cycle_mid = _f(metrics.get("cycle_mid_profit"))
    annual = list(metrics.get("annual_history") or [])

    p4, p5, note_bits = _determine_p4_p5(
        p3, company_type, cycle_mid, annual, note_bits
    )

    status = "PASS" if np_parent is not None else "HOLD"
    warn.extend(_build_warnings(status, p3, p4))

    return {
        "status": status,
        "P1_reported": np_parent,
        "P1_source": p1_source or None,
        "P1_source_priority": list(_P1_SOURCE_PRIORITY),
        "P2_deducted": np_adj,
        "p2_proxy": p2_proxy,
        "P3_adjusted": p3,
        "P4_normalized": p4,
        # C5-4：非周期企业不输出无意义 P5
        "P5_cycle_mid": p5 if "周期" in company_type else None,
        "adjustments_applied": applied,
        "unit": "CNY",
        "note": "；".join(b for b in note_bits if b),
        "warnings": warn,
    }


def pe_base_for_type(company_type: str, pe_cfg: dict[str, Any]) -> float:
    if "成长" in company_type:
        return float(pe_cfg.get("growth_base", 28))
    if "周期" in company_type:
        return float(pe_cfg.get("cyclical_base", 12))
    return float(pe_cfg.get("stable_base", 18))


def run_pe_scenarios(
    profit: dict[str, Any],
    company_type: str,
    pe_cfg: dict[str, Any],
    forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p4 = _f(profit.get("P4_normalized"))
    # C8-3：优先用预测 base 年利润作 PE 利润基础
    from .forecast import forecast_base_profit

    forecast_base = forecast_base_profit(forecast)
    profit_basis_value = forecast_base if forecast_base is not None else p4
    profit_basis_name = (
        "forecast.base.np" if forecast_base is not None else "P4_normalized"
    )
    if profit_basis_value is None:
        return {
            "status": "N/A",
            "reason": "数据缺失：无标准化利润/预测利润，无法做 PE",
            "model_code": "PE",
            "applicability": "N/A",
        }
    if profit_basis_value <= 0:
        return {
            "status": "N/A",
            "reason": (
                f"模型不适用（非数据缺失）：利润基础={profit_basis_value:.2f}≤0，"
                "亏损/微利期禁止输出负PE或无意义PE；请以 PB / 反向估值为主"
            ),
            "model_code": "PE",
            "applicability": "N/A",
        }
    base_pe = pe_base_for_type(company_type, pe_cfg)
    bear_m = float(pe_cfg.get("bear_mult", 0.75))
    bull_m = float(pe_cfg.get("bull_mult", 1.25))
    # 情景利润优先取预测引擎；否则退回倍数缩放（兼容）
    fsc = (forecast or {}).get("scenarios") or {}
    if fsc.get("bear") and fsc.get("base") and fsc.get("bull"):
        profits = {
            "bear": float(fsc["bear"]["np"]),
            "base": float(fsc["base"]["np"]),
            "bull": float(fsc["bull"]["np"]),
        }
    else:
        profits = {
            "bear": profit_basis_value * 0.85,
            "base": profit_basis_value,
            "bull": profit_basis_value * 1.15,
        }
    scenarios = {
        "bear": {"pe": base_pe * bear_m, "profit": profits["bear"]},
        "base": {"pe": base_pe, "profit": profits["base"]},
        "bull": {"pe": base_pe * bull_m, "profit": profits["bull"]},
    }
    for scenario in scenarios.values():
        scenario["equity_value"] = scenario["pe"] * scenario["profit"]
    calib = str(pe_cfg.get("calibration_status") or "uncalibrated")
    out: dict[str, Any] = {
        "status": "PASS",
        "model_code": "PE",
        "applicability": "A",
        "profit_basis": profit_basis_name,
        "profit_basis_value": profit_basis_value,
        "parameter_source": "model_parameters.yaml pe.*",
        "calibration_status": calib,
        "scenarios": scenarios,
    }
    # C9-2：未校准 / 无样本 → 强制复核标记（情景仍可算，非正式定稿）
    if calib in ("uncalibrated", "none", ""):
        out["review_required"] = True
        out["review_flag"] = "REVIEW_REQUIRED"
        out["applicability"] = "B"
        out["note"] = (
            "PE 参数未校准（uncalibrated）：倍数仅为占位，结论须人工复核（REVIEW_REQUIRED）"
        )
    else:
        out["review_required"] = False
        out["review_flag"] = "OK"
    return out


def run_cycle_pe(
    profit: dict[str, Any],
    company_type: str,
    pe_cfg: dict[str, Any],
) -> dict[str, Any]:
    """周期 PE：仅强周期型；利润基础优先 P5。"""
    if "周期" not in str(company_type or ""):
        return {
            "status": "N/A",
            "reason": "非周期型企业，周期PE不适用",
            "model_code": "CYCLE_PE",
            "applicability": "N/A",
        }
    p5 = _f(profit.get("P5_cycle_mid"))
    if p5 is None:
        p5 = _f(profit.get("P4_normalized"))
    if p5 is None:
        return {
            "status": "N/A",
            "reason": "数据缺失：无周期中枢利润 P5",
            "model_code": "CYCLE_PE",
            "applicability": "N/A",
        }
    if p5 <= 0:
        return {
            "status": "N/A",
            "reason": f"模型不适用（非数据缺失）：P5={p5:.2f}≤0",
            "model_code": "CYCLE_PE",
            "applicability": "N/A",
        }
    base_pe = float(pe_cfg.get("cyclical_base", 12))
    bear_m = float(pe_cfg.get("bear_mult", 0.75))
    bull_m = float(pe_cfg.get("bull_mult", 1.25))
    scenarios = {
        "bear": {"pe": base_pe * bear_m, "profit": p5 * 0.85},
        "base": {"pe": base_pe, "profit": p5},
        "bull": {"pe": base_pe * bull_m, "profit": p5 * 1.15},
    }
    for s in scenarios.values():
        s["equity_value"] = s["pe"] * s["profit"]
    return {
        "status": "PASS",
        "model_code": "CYCLE_PE",
        "applicability": "A",
        "profit_basis": "P5_cycle_mid",
        "parameter_source": "model_parameters.yaml pe.cyclical_base",
        "scenarios": scenarios,
        "equity_value": scenarios["base"]["equity_value"],
        "note": "用周期中枢利润×周期PE，避免景气高点外推",
    }


def _pb_quality_haircut(
    metrics: dict[str, Any], pb_cfg: dict[str, Any]
) -> tuple[float, list[str], dict[str, Any]]:
    """净资产质量折价因子（0~1）；1=不折价。Stage C / 方案 9.8。"""
    factors: list[str] = []
    haircut = 1.0
    detail: dict[str, Any] = {}

    # 显式覆盖
    explicit = _f(pb_cfg.get("quality_haircut") or metrics.get("nav_quality_haircut"))
    if explicit is not None:
        h = max(0.3, min(1.0, explicit))
        return h, [f"显式质量折价={h:.2f}"], {"explicit": h}

    roe = _f(metrics.get("roe"))
    if roe is not None:
        detail["roe"] = roe
        if roe < 0:
            haircut *= 0.70
            factors.append(f"ROE={roe:.1f}%<0 → ×0.70")
        elif roe < 5:
            haircut *= 0.85
            factors.append(f"ROE={roe:.1f}%<5 → ×0.85")
        elif roe >= 15:
            haircut *= min(1.05, 1.0 + (roe - 15) * 0.005)
            factors.append(f"ROE={roe:.1f}%≥15 → 轻溢价×{haircut:.2f}")

    debt = _f(metrics.get("debt_to_asset") or metrics.get("debt_to_equity"))
    if debt is not None:
        detail["debt"] = debt
        # 资产负债率常用 0-100；产权比率也可能 >100
        if debt >= 70:
            haircut *= 0.85
            factors.append(f"杠杆={debt:.1f}≥70 → ×0.85")
        elif debt >= 55:
            haircut *= 0.92
            factors.append(f"杠杆={debt:.1f}≥55 → ×0.92")

    goodwill_pct = _f(metrics.get("goodwill_to_equity_pct") or metrics.get("goodwill_pct"))
    if goodwill_pct is not None and goodwill_pct >= 20:
        detail["goodwill_pct"] = goodwill_pct
        haircut *= 0.90
        factors.append(f"商誉占权益={goodwill_pct:.1f}%≥20 → ×0.90")

    ar_days = _f(metrics.get("ar_days"))
    if ar_days is not None and ar_days >= 120:
        detail["ar_days"] = ar_days
        haircut *= 0.92
        factors.append(f"应收天数={ar_days:.0f}≥120 → ×0.92")

    inv_days = _f(metrics.get("inventory_days"))
    if inv_days is not None and inv_days >= 180:
        detail["inventory_days"] = inv_days
        haircut *= 0.92
        factors.append(f"存货天数={inv_days:.0f}≥180 → ×0.92")

    # 配置上下限
    floor = float(pb_cfg.get("quality_haircut_floor", 0.55))
    haircut = max(floor, min(1.10, haircut))
    if not factors:
        factors.append("未触发质量折价规则")
    return haircut, factors, detail


def run_pb(
    metrics: dict[str, Any], company_type: str, pb_cfg: dict[str, Any]
) -> dict[str, Any]:
    bps = _f(metrics.get("bps"))
    # C3-2：PB/股权价值用总股本；禁止用流通股本冒充
    shares = _f(metrics.get("total_shares"))
    if shares is None:
        shares = _f(metrics.get("shares"))
    float_shares = _f(metrics.get("float_shares"))
    if bps is None or bps <= 0 or shares is None or shares <= 0:
        return {
            "status": "N/A",
            "reason": "净资产/总股本缺失",
            "model_code": "PB",
            "applicability": "C",
        }
    nav = bps * shares
    base_mult = float(
        pb_cfg.get("cyclical_base", 1.2)
        if "周期" in company_type
        else pb_cfg.get("stable_base", 2.0)
    )
    haircut, q_factors, q_detail = _pb_quality_haircut(metrics, pb_cfg)
    # 质量折价作用在净资产（可变现近似），倍数仍用类型基数
    adjusted_nav = nav * haircut
    mult = base_mult
    note = (
        "账面净资产=BPS×总股本；已做质量折价≠可变现净资产；仅作交叉验证"
    )
    if float_shares is not None and abs(float_shares - shares) > 1e-6:
        note += f"；流通股本({float_shares:.0f})≠总股本，市值/PB 不混用流通口径"
    return {
        "status": "PASS",
        "model_code": "PB",
        "applicability": "B",
        "net_assets": nav,
        "net_assets_quality_adjusted": adjusted_nav,
        "quality_haircut": haircut,
        "quality_factors": q_factors,
        "quality_detail": q_detail,
        "pb_multiple": mult,
        "pb_multiple_raw": base_mult,
        "equity_value": adjusted_nav * mult,
        "shares_basis": "total",
        "shares_used": shares,
        "note": note + "；" + "；".join(q_factors[:4]),
    }


def run_sotp(
    inputs: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """SOTP 首期：需 segments=[{name, equity_value|ev, ...}]；否则 N/A。"""
    cfg = cfg or {}
    model_code = "SOTP"
    segments = inputs.get("segments") or inputs.get("business_segments") or cfg.get("segments")
    if not isinstance(segments, list) or not segments:
        return {
            "status": "N/A",
            "model_code": model_code,
            "applicability": "N/A",
            "reason": "缺业务分部 segments，SOTP 不适用",
        }
    rows: list[dict[str, Any]] = []
    total = 0.0
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        name = str(seg.get("name") or seg.get("segment") or "segment")
        val = _f(seg.get("equity_value") or seg.get("ev") or seg.get("value"))
        if val is None:
            continue
        rows.append(
            {
                "name": name,
                "equity_value": val,
                "model": seg.get("model") or "injected",
            }
        )
        total += val
    if not rows:
        return {
            "status": "N/A",
            "model_code": model_code,
            "applicability": "N/A",
            "reason": "分部无有效 equity_value/ev",
        }
    net_debt = _f(inputs.get("net_debt")) or 0.0
    corporate = _f(inputs.get("corporate_costs_pv") or cfg.get("corporate_costs_pv")) or 0.0
    equity = total - net_debt - corporate
    calib = str(cfg.get("calibration_status") or "uncalibrated")
    out: dict[str, Any] = {
        "status": "PASS",
        "model_code": model_code,
        "applicability": "B",
        "segments": rows,
        "sum_segments": total,
        "net_debt": net_debt,
        "corporate_costs_pv": corporate,
        "equity_value": equity,
        "note": "SOTP=Σ分部 − 净债务 − 总部成本；分部价值须外部注入",
        "calibration_status": calib,
    }
    if calib == "uncalibrated":
        out["review_required"] = True
        out["review_flag"] = "REVIEW_REQUIRED"
    return out


def _extract_dividend_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """提取并归一化分红输入字段。"""
    dps = _f(inputs.get("dividend_per_share") or inputs.get("dps"))
    total_div = _f(inputs.get("total_cash_dividend"))
    shares = _f(inputs.get("total_shares") or inputs.get("shares"))
    close = _f(inputs.get("close"))
    mcap = _f(inputs.get("market_cap_total") or inputs.get("market_cap"))
    trailing_yield = _f(inputs.get("dividend_yield"))

    if dps is None and total_div is not None and shares and shares > 0:
        dps = total_div / shares
    if trailing_yield is None and dps is not None and close and close > 0:
        trailing_yield = dps / close
    if total_div is None and dps is not None and shares and shares > 0:
        total_div = dps * shares

    return {
        "dps": dps,
        "total_div": total_div,
        "shares": shares,
        "close": close,
        "mcap": mcap,
        "trailing_yield": trailing_yield,
    }


def _validate_dividend_inputs(
    dps: float | None, total_div: float | None
) -> dict[str, Any] | None:
    """验证分红输入，无效返回 N/A 响应。"""
    if (dps is None or dps <= 0) and (total_div is None or total_div <= 0):
        return {
            "status": "N/A",
            "reason": "无实际分红（缺 DPS/现金分红）",
            "model_code": "DIVIDEND_A",
            "applicability": "N/A",
            "variant": "actual",
        }
    return None


def _build_dividend_a_response(
    dps: float | None,
    total_div: float | None,
    shares: float | None,
    mcap: float | None,
    trailing_yield: float | None,
    yld: float,
) -> dict[str, Any]:
    """构建股息 A 响应。"""
    cash = total_div if total_div and total_div > 0 else (dps or 0) * (shares or 0)
    if yld <= 0 or cash <= 0:
        return {
            "status": "N/A",
            "reason": "实际分红或要求收益率非法",
            "model_code": "DIVIDEND_A",
            "applicability": "N/A",
            "variant": "actual",
        }
    equity = cash / yld
    return {
        "status": "PASS",
        "model_code": "DIVIDEND_A",
        "applicability": "B",
        "variant": "actual",
        "dividend_per_share": dps,
        "total_cash_dividend": cash,
        "trailing_yield": trailing_yield,
        "required_yield": yld,
        "equity_value": equity,
        "market_cap_ref": mcap,
        "note": "实际分红资本化；不假设分红可持续抬升",
    }


def run_dividend_a(
    inputs: dict[str, Any], div_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """股息 A：实际分红模型。无实际分红 → N/A（C9-4）。"""
    div_cfg = div_cfg or {}
    extracted = _extract_dividend_inputs(inputs)

    validation = _validate_dividend_inputs(extracted["dps"], extracted["total_div"])
    if validation:
        return validation

    yld = float(div_cfg.get("actual_yield_cap") or div_cfg.get("target_yield") or 0.03)
    return _build_dividend_a_response(
        extracted["dps"],
        extracted["total_div"],
        extracted["shares"],
        extracted["mcap"],
        extracted["trailing_yield"],
        yld,
    )


def run_dividend_b(
    profit: dict[str, Any], div_cfg: dict[str, Any]
) -> dict[str, Any]:
    """股息 B：可持续分红反推（payout×P4 / 目标股息率）。"""
    p4 = _f(profit.get("P4_normalized"))
    if p4 is None or p4 <= 0:
        return {
            "status": "N/A",
            "reason": "无可持续利润口径",
            "model_code": "DIVIDEND_B",
            "applicability": "N/A",
            "variant": "sustainable_reverse",
        }
    payout = float(div_cfg.get("default_payout", 0.35))
    yld = float(div_cfg.get("target_yield", 0.03))
    if yld <= 0:
        return {
            "status": "N/A",
            "reason": "目标股息率非法",
            "model_code": "DIVIDEND_B",
            "applicability": "N/A",
            "variant": "sustainable_reverse",
        }
    sustainable = p4 * payout
    value = sustainable / yld
    return {
        "status": "PASS",
        "model_code": "DIVIDEND_B",
        "applicability": "B",
        "variant": "sustainable_reverse",
        "sustainable_dividend": sustainable,
        "target_yield": yld,
        "payout_ratio": payout,
        "equity_value": value,
        "note": "可持续分红反推；未校验实际分红能力时仅作交叉参考",
    }


def run_dividend_reverse(
    profit: dict[str, Any], div_cfg: dict[str, Any]
) -> dict[str, Any]:
    """兼容旧名：等价于股息 B。"""
    out = run_dividend_b(profit, div_cfg)
    # 旧键仍可被报告识别
    if out.get("model_code") == "DIVIDEND_B":
        out = {**out, "legacy_alias": "DIVIDEND_YIELD"}
    return out


def run_dividend_models(
    inputs: dict[str, Any],
    profit: dict[str, Any],
    div_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """C9-4：同时产出 A（实际）与 B（可持续反推）。"""
    cfg = div_cfg or {}
    a = run_dividend_a(inputs, cfg)
    b = run_dividend_b(profit, cfg)
    # DIVIDEND_YIELD 保留为 B 的兼容投影
    yield_compat = {
        **b,
        "model_code": "DIVIDEND_YIELD",
        "alias_of": "DIVIDEND_B",
        "note": (b.get("note") or "") + "；兼容键 DIVIDEND_YIELD→B",
    }
    return {"DIVIDEND_A": a, "DIVIDEND_B": b, "DIVIDEND_YIELD": yield_compat}


def run_dcf_simple(
    profit: dict[str, Any], dcf_cfg: dict[str, Any]
) -> dict[str, Any]:
    """利润资本化代理（非正式 DCF）。正式 FCFF/WACC/桥接另模块。"""
    p4 = _f(profit.get("P4_normalized"))
    wacc = float(dcf_cfg.get("wacc", 0.09))
    g = float(dcf_cfg.get("g", 0.03))
    years = int(dcf_cfg.get("years", 5))
    model_code = "PROFIT_CAP_PROXY"
    if p4 is None:
        return {
            "status": "N/A",
            "reason": "数据缺失：无标准化利润 P4，无法做利润资本化代理",
            "model_code": model_code,
            "applicability": "N/A",
        }
    if p4 <= 0:
        return {
            "status": "N/A",
            "reason": (
                f"模型不适用（非数据缺失）：P4={p4:.2f}≤0，"
                "亏损期禁止以利润折现；请以 PB / 反向估值为主"
            ),
            "model_code": model_code,
            "applicability": "N/A",
        }
    if wacc <= g:
        return {
            "status": "N/A",
            "reason": "E008: WACC 不大于永续增长率",
            "model_code": model_code,
            "applicability": "N/A",
        }
    # 首期简化：用标准化利润近似 FCFF，增长率 g — 仅 PROXY
    fcff0 = p4
    pv = 0.0
    fcff = fcff0
    for t in range(1, years + 1):
        fcff = fcff0 * ((1 + g) ** t)
        pv += fcff / ((1 + wacc) ** t)
    tv = (fcff * (1 + g)) / (wacc - g)
    pv += tv / ((1 + wacc) ** years)
    return {
        "status": "PROXY",
        "model_code": model_code,
        "applicability": "C",
        "wacc": wacc,
        "g": g,
        "years": years,
        "equity_value": pv,
        "note": "PROFIT_CAP_PROXY：P4≈FCFF 的简化资本化，非正式 DCF",
        "warnings": ["非正式 DCF；缺 CAPEX/ΔNWC/EV→Equity 桥", "终值占比较高时需敏感性分析"],
    }


def run_ev_ebitda(
    inputs: dict[str, Any],
    profit: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """EV/EBITDA 首期：缺 EBITDA → N/A；有则倍数估值 + 简易 EV→Equity。"""
    del profit  # 首期仅使用 EBITDA 与桥接输入，保留统一模型签名。
    cfg = cfg or {}
    model_code = "EV_EBITDA"
    ebitda = _f(inputs.get("ebitda") or inputs.get("EBITDA"))
    if ebitda is None:
        # 粗代理：P4 / (1-t) 不可靠；首期直接 N/A
        return {
            "status": "N/A",
            "model_code": model_code,
            "applicability": "N/A",
            "reason": "缺 EBITDA，EV/EBITDA 不适用",
        }
    if ebitda <= 0:
        return {
            "status": "N/A",
            "model_code": model_code,
            "applicability": "N/A",
            "reason": f"EBITDA={ebitda}≤0，模型不适用",
        }
    mult = float(cfg.get("multiple", cfg.get("base_multiple", 8.0)))
    if mult <= 0:
        return {
            "status": "N/A",
            "model_code": model_code,
            "applicability": "N/A",
            "reason": "EV/EBITDA 倍数非法",
        }
    enterprise_value = ebitda * mult
    net_debt = _f(inputs.get("net_debt"))
    if net_debt is None:
        cash = _f(inputs.get("cash"))
        debt = _f(inputs.get("total_debt") or inputs.get("interest_bearing_debt"))
        if cash is not None or debt is not None:
            net_debt = (debt or 0.0) - (cash or 0.0)
    bridge_ok = net_debt is not None
    equity = enterprise_value - (net_debt or 0.0)
    calib = str(cfg.get("calibration_status") or "uncalibrated")
    out: dict[str, Any] = {
        "status": "PASS" if bridge_ok else "PROXY",
        "model_code": model_code,
        "applicability": "B" if bridge_ok else "C",
        "ebitda": ebitda,
        "multiple": mult,
        "enterprise_value": enterprise_value,
        "net_debt": net_debt,
        "equity_value": equity,
        "note": (
            "EV/EBITDA 首期实现"
            + ("" if bridge_ok else "；缺净债务，股权价值=EV 近似")
        ),
        "calibration_status": calib,
    }
    if calib == "uncalibrated":
        out["review_required"] = True
        out["review_flag"] = "REVIEW_REQUIRED"
    if not bridge_ok:
        out["role"] = "proxy_cross"
    return out


def run_reverse(
    market_cap: float | None,
    assumed_pe: float,
    profit: dict[str, Any],
) -> dict[str, Any]:
    if market_cap is None or market_cap <= 0:
        return {"status": "N/A", "reason": "市值缺失", "model_code": "REVERSE"}
    if assumed_pe <= 0:
        return {"status": "N/A", "reason": "假设PE非法", "model_code": "REVERSE"}
    implied = market_cap / assumed_pe
    base = _f(profit.get("P4_normalized"))
    out: dict[str, Any] = {
        "status": "PASS",
        "model_code": "REVERSE",
        "assumed_pe": assumed_pe,
        "implied_profit": implied,
        "market_cap": market_cap,
    }
    if base is None or base <= 0:
        out["implied_cagr"] = None
        out["warnings"] = ["E009: 基期利润≤0，禁止直接计算利润CAGR"]
    else:
        # 隐含 3 年 CAGR
        out["implied_cagr_3y"] = (implied / base) ** (1 / 3) - 1.0
        if implied > base * 1.15:
            out["expectation_gap"] = "预期偏高"
        elif implied < base * 0.85:
            out["expectation_gap"] = "预期偏低"
        else:
            out["expectation_gap"] = "预期大致匹配"
    return out


def build_scenarios(
    profit: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """兼容入口：委托 forecast.run_forecast（驱动变量表）。"""
    from .forecast import run_forecast

    return run_forecast(profit, metrics or {}, profile)
