"""正式 DCF（C9-3）：FCFF → WACC 折现 → 终值 → EV→Equity 桥。

与 PROFIT_CAP_PROXY 严格分离：缺 CAPEX / ΔNWC（且无显式 FCFF）时输出 N/A，
不得静默用再投资率代理冒充正式 DCF。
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


def _project_fcff(
    base_fcff: float,
    g_explicit: float,
    years: int,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for t in range(1, years + 1):
        fcff = base_fcff * ((1.0 + g_explicit) ** t)
        rows.append({"year": float(t), "fcff": fcff})
    return rows


def run_dcf_formal(
    inputs: dict[str, Any],
    profit: dict[str, Any],
    dcf_cfg: dict[str, Any] | None = None,
    *,
    forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """正式 DCF。验收：WACC≤g 阻断；缺 CAPEX/ΔNWC→N/A；终值占比警告。

    ``forecast`` 保留兼容；正式路径不靠预测静默补 CAPEX。
    """
    del forecast  # 正式 DCF 不把预测代理升格为完整输入
    return _execute_dcf_formal(inputs, profit, dcf_cfg)


def _execute_dcf_formal(
    inputs: dict[str, Any], profit: dict[str, Any], dcf_cfg: dict[str, Any] | None
) -> dict[str, Any]:
    """执行正式 DCF 核心逻辑。"""
    cfg = dcf_cfg or {}
    model_code = "DCF_FORMAL"
    wacc = float(cfg.get("wacc", 0.09))
    g = float(cfg.get("g", 0.03))
    years = int(cfg.get("years", 5))
    g_explicit = float(cfg.get("g_explicit", g))
    tv_warn_ratio = float(
        cfg.get("terminal_value_warn_ratio", cfg.get("tv_warn_ratio", 0.75))
    )

    if wacc <= g:
        return _wacc_le_g_response(model_code)

    fcff0, missing = _compute_fcff0(inputs, profit)
    if fcff0 is None:
        return _missing_inputs_response(model_code, missing)
    if fcff0 <= 0:
        return _fcff_le_zero_response(model_code, fcff0)

    explicit = _project_fcff(fcff0, g_explicit, years)
    pv_explicit, explicit_with_pv = _discount_explicit(explicit, wacc)

    fcff_n = explicit_with_pv[-1]["fcff"]
    tv, pv_tv = _compute_terminal_value(fcff_n, g, wacc, years)
    enterprise_value = pv_explicit + pv_tv

    net_debt = _compute_net_debt(inputs)
    bridge_incomplete = net_debt is None
    equity_value, bridge_note = _compute_equity_value(
        enterprise_value, net_debt, inputs
    )

    tv_share = pv_tv / enterprise_value if enterprise_value else None
    warnings = _build_warnings(missing, tv_share, tv_warn_ratio, net_debt is None)
    applicability = "A" if not warnings and not bridge_incomplete else "B"

    return _build_dcf_formal_result(
        model_code=model_code,
        applicability=applicability,
        wacc=wacc,
        g=g,
        g_explicit=g_explicit,
        years=years,
        fcff0=fcff0,
        explicit=explicit_with_pv,
        pv_explicit=pv_explicit,
        terminal_value=tv,
        pv_terminal=pv_tv,
        terminal_value_share=tv_share,
        enterprise_value=enterprise_value,
        net_debt=net_debt,
        equity_value=equity_value,
        bridge_complete=not bridge_incomplete,
        bridge_note=bridge_note,
        warnings=warnings,
        missing_inputs=missing,
        inputs=inputs,
    )


def _wacc_le_g_response(model_code: str) -> dict[str, Any]:
    return {
        "status": "N/A",
        "model_code": model_code,
        "applicability": "N/A",
        "reason": "E008: WACC 不大于永续增长率",
        "hard_stop": "WACC_LE_G",
    }


def _missing_inputs_response(model_code: str, missing: list[str]) -> dict[str, Any]:
    capex_delta = [m for m in missing if m in ("capex", "delta_nwc")]
    return {
        "status": "N/A",
        "model_code": model_code,
        "applicability": "N/A",
        "reason": (
            "正式 DCF 缺 FCFF 组件："
            + ",".join(capex_delta)
            + "；请用 PROFIT_CAP_PROXY 作参考或补全 CAPEX/ΔNWC"
        ),
        "missing_inputs": missing,
    }


def _fcff_le_zero_response(model_code: str, fcff0: float | None) -> dict[str, Any]:
    return {
        "status": "N/A",
        "model_code": model_code,
        "applicability": "N/A",
        "reason": "FCFF≤0 或无法构建，正式 DCF 不适用",
        "fcff0": fcff0,
    }


def _compute_fcff0(
    inputs: dict[str, Any], profit: dict[str, Any]
) -> tuple[float | None, list[str]]:
    fcff0 = _f(inputs.get("fcff") or inputs.get("fcff_ttm") or inputs.get("fcff0"))
    nopat = _f(inputs.get("nopat"))
    capex = _f(inputs.get("capex"))
    delta_nwc = _f(inputs.get("delta_nwc") or inputs.get("dnwc"))
    da = _f(inputs.get("da") or inputs.get("depreciation"))
    missing: list[str] = []

    if fcff0 is None:
        if nopat is None:
            nopat = _f(profit.get("P4_normalized"))
            if nopat is not None:
                missing.append("nopat_proxied_by_P4")
        if capex is None:
            missing.append("capex")
        if delta_nwc is None:
            missing.append("delta_nwc")
        if "capex" in missing or "delta_nwc" in missing:
            return None, missing
        # capex 为正=开支额；为负=现金流出记账
        if capex is not None and capex < 0:
            fcff0 = (nopat or 0.0) + (da or 0.0) + capex - (delta_nwc or 0.0)
        else:
            fcff0 = (nopat or 0.0) + (da or 0.0) - (capex or 0.0) - (delta_nwc or 0.0)

    return fcff0, missing


def _compute_net_debt(inputs: dict[str, Any]) -> float | None:
    net_debt = _f(inputs.get("net_debt"))
    cash = _f(inputs.get("cash"))
    total_debt = _f(inputs.get("total_debt") or inputs.get("interest_bearing_debt"))
    if net_debt is None and (cash is not None or total_debt is not None):
        net_debt = (total_debt or 0.0) - (cash or 0.0)
    return net_debt


def _compute_equity_value(
    enterprise_value: float, net_debt: float | None, inputs: dict[str, Any]
) -> tuple[float, str]:
    minorities = _f(inputs.get("minority_interest")) or 0.0
    associates = _f(inputs.get("associates_equity")) or 0.0

    if net_debt is None:
        return enterprise_value, "缺 net_debt：股权价值暂=EV（桥不完整）"
    return (
        enterprise_value - net_debt - minorities + associates,
        "EV - net_debt - minorities + associates",
    )


def _discount_explicit(
    explicit: list[dict[str, float]], wacc: float
) -> tuple[float, list[dict[str, float]]]:
    pv_explicit = 0.0
    for row in explicit:
        t = int(row["year"])
        row["pv"] = row["fcff"] / ((1.0 + wacc) ** t)
        pv_explicit += row["pv"]
    return pv_explicit, explicit


def _compute_terminal_value(
    fcff_n: float, g: float, wacc: float, years: int
) -> tuple[float, float]:
    tv = fcff_n * (1.0 + g) / (wacc - g)
    pv_tv = tv / ((1.0 + wacc) ** years)
    return tv, pv_tv


def _build_warnings(
    missing: list[str], tv_share: float | None, tv_warn_ratio: float, bridge_incomplete: bool
) -> list[str]:
    warnings: list[str] = []
    if tv_share is not None and tv_share >= tv_warn_ratio:
        warnings.append(
            f"终值占比 {tv_share:.1%} ≥ {tv_warn_ratio:.0%}，结论对 g/WACC 极敏感"
        )
    if "nopat_proxied_by_P4" in missing:
        warnings.append("NOPAT 由 P4 代理，正式度降级为条件通过")
    if bridge_incomplete:
        warnings.append("缺 net_debt：股权价值暂=EV（桥不完整）")
    return warnings


def _build_dcf_formal_result(
    model_code: str,
    applicability: str,
    wacc: float,
    g: float,
    g_explicit: float,
    years: int,
    fcff0: float,
    explicit: list[dict[str, float]],
    pv_explicit: float,
    terminal_value: float,
    pv_terminal: float,
    terminal_value_share: float | None,
    enterprise_value: float,
    net_debt: float | None,
    equity_value: float,
    bridge_complete: bool,
    bridge_note: str,
    warnings: list[str],
    missing_inputs: list[str],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "status": "PASS",
        "model_code": model_code,
        "applicability": applicability,
        "wacc": wacc,
        "g": g,
        "g_explicit": g_explicit,
        "years": years,
        "fcff0": fcff0,
        "explicit_period": explicit,
        "pv_explicit": pv_explicit,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "terminal_value_share": terminal_value_share,
        "enterprise_value": enterprise_value,
        "net_debt": net_debt,
        "equity_value": equity_value,
        "bridge": {
            "enterprise_value": enterprise_value,
            "net_debt": net_debt,
            "minorities": _f(inputs.get("minority_interest")) or 0.0,
            "associates": _f(inputs.get("associates_equity")) or 0.0,
            "equity_value": equity_value,
            "complete": bridge_complete,
            "note": bridge_note,
        },
        "warnings": warnings,
        "missing_inputs": missing_inputs,
        "note": "正式 DCF（FCFF/WACC/终值/EV→Equity）；与 PROFIT_CAP_PROXY 分离",
    }
