"""财务质量评价（方案第六章首期最小集）。

不输出综合打分；各类指标与风险信号并列，阈值仅作待校准占位。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        if x != x:
            return None
    except (TypeError, ValueError):
        return None
    return x


def _metric(name: str, value: float | None, unit: str, note: str = "") -> dict[str, Any]:
    return {
        "name": name,
        "value": value,
        "unit": unit,
        "available": value is not None,
        "note": note,
    }


def _signal(
    signal_id: str,
    title: str,
    *,
    severity: str,
    evidence: str,
    review_status: str = "DRAFT",
) -> dict[str, Any]:
    return {
        "signal_id": signal_id,
        "title": title,
        "severity": severity,
        "evidence": evidence,
        "review_status": review_status,
    }


def _quality_values(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {
        key: _f(metrics.get(key))
        for key in (
            "gross_margin_pct",
            "net_margin_pct",
            "roe",
            "cfo_to_np_pct",
            "cfo_to_sales_pct",
            "ar_days",
            "inventory_days",
            "debt_to_asset",
            "interest_cover",
            "current_ratio",
            "expense_ratio_pct",
            "fixed_asset_pct",
            "np_parent",
            "np_adj",
        )
    }


def _quality_categories(values: dict[str, float | None]) -> dict[str, Any]:
    return {
        "profitability": [
            _metric("毛利率", values["gross_margin_pct"], "%"),
            _metric("销售净利率", values["net_margin_pct"], "%"),
            _metric("ROE", values["roe"], "%"),
        ],
        "cashflow": [
            _metric(
                "经营现金流/净利润",
                values["cfo_to_np_pct"],
                "%",
                "akshare 比率字段，非自行相除",
            ),
            _metric("经营现金流/销售收入", values["cfo_to_sales_pct"], "%"),
        ],
        "operating": [
            _metric("应收账款周转天数", values["ar_days"], "天"),
            _metric("存货周转天数", values["inventory_days"], "天"),
        ],
        "leverage": [
            _metric("资产负债率", values["debt_to_asset"], "%"),
            _metric("利息保障倍数", values["interest_cover"], "x"),
            _metric("流动比率", values["current_ratio"], "x"),
        ],
        "rd_capex": [
            _metric(
                "三项费用比重",
                values["expense_ratio_pct"],
                "%",
                "研发/销售/管理费用合集代理；非纯研发费率",
            ),
            _metric(
                "固定资产比重",
                values["fixed_asset_pct"],
                "%",
                "重资产强度代理；正式 CAPEX 率待补",
            ),
        ],
    }


def _quality_signals(values: dict[str, float | None]) -> list[dict[str, Any]]:
    cfo_np = values["cfo_to_np_pct"]
    ar_days = values["ar_days"]
    inv_days = values["inventory_days"]
    debt = values["debt_to_asset"]
    interest_cover = values["interest_cover"]
    np_parent = values["np_parent"]
    np_adj = values["np_adj"]
    signals: list[dict[str, Any]] = []
    if cfo_np is not None and cfo_np < 50 and (np_parent is not None and np_parent > 0):
        signals.append(
            _signal(
                "Q_CFO_NP_LOW",
                "利润现金含量偏低",
                severity="HIGH",
                evidence=f"经营现金流/净利润={cfo_np:.1f}% < 50%（待校准阈值）",
            )
        )
    if ar_days is not None and ar_days > 120:
        signals.append(
            _signal(
                "Q_AR_DAYS_HIGH",
                "应收周转偏慢",
                severity="MEDIUM",
                evidence=f"应收账款周转天数={ar_days:.0f} 天 > 120（待校准）",
            )
        )
    if inv_days is not None and inv_days > 180:
        signals.append(
            _signal(
                "Q_INV_DAYS_HIGH",
                "存货周转偏慢",
                severity="MEDIUM",
                evidence=f"存货周转天数={inv_days:.0f} 天 > 180（待校准）",
            )
        )
    if debt is not None and debt >= 70:
        signals.append(
            _signal(
                "Q_LEVERAGE_HIGH",
                "杠杆偏高",
                severity="MEDIUM",
                evidence=f"资产负债率={debt:.1f}% ≥ 70%（待校准）",
            )
        )
    if interest_cover is not None and 0 < interest_cover < 2:
        signals.append(
            _signal(
                "Q_INTEREST_COVER_LOW",
                "利息保障偏弱",
                severity="HIGH",
                evidence=f"利息支付倍数={interest_cover:.2f} < 2（待校准）",
            )
        )
    current_ratio = values.get("current_ratio")
    if current_ratio is not None and 0 < current_ratio < 1.0:
        signals.append(
            _signal(
                "Q_CURRENT_RATIO_LOW",
                "短期偿债偏紧",
                severity="MEDIUM",
                evidence=f"流动比率={current_ratio:.2f} < 1.0（待校准）",
            )
        )
    if (
        np_parent is not None
        and np_adj is not None
        and abs(np_parent) > 1
        and abs(np_parent - np_adj) / abs(np_parent) > 0.3
    ):
        signals.append(
            _signal(
                "Q_NONREC_GAP",
                "经常性与报告利润偏离大",
                severity="MEDIUM",
                evidence=(
                    f"|P1-P2|/|P1|="
                    f"{abs(np_parent - np_adj) / abs(np_parent) * 100:.1f}% > 30%"
                ),
            )
        )
    return signals


def evaluate_financial_quality(metrics: dict[str, Any]) -> dict[str, Any]:
    """按盈利/现金流/营运/负债/研发资本开支五类输出指标与风险信号。"""
    values = _quality_values(metrics)
    categories = _quality_categories(values)
    available = sum(
        1
        for items in categories.values()
        for m in items
        if m.get("available")
    )
    return {
        "status": "PASS" if available >= 4 else "PARTIAL",
        "categories": categories,
        "signals": _quality_signals(values),
        "available_metric_count": available,
        "note": "阈值未校准；信号仅提示复核，不自动生成买卖结论",
    }


def _high_quality_signals(quality: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        signal
        for signal in (quality or {}).get("signals") or []
        if str(signal.get("severity") or "").upper() == "HIGH"
    ]


def _quality_adjusted_model(
    pe_model: dict[str, Any], high: list[dict[str, Any]]
) -> dict[str, Any]:
    out = dict(pe_model)
    order = ["A", "B", "C"]
    cur = str(out.get("applicability") or "A")
    idx = order.index(cur) if cur in order else 0
    step = 2 if len(high) >= 2 else 1
    new_idx = min(len(order) - 1, idx + step)
    out["applicability"] = order[new_idx]
    haircut = min(0.25, 0.08 * len(high))
    scenarios = {}
    for name, row in (out.get("scenarios") or {}).items():
        adjusted = dict(row)
        if adjusted.get("equity_value") is not None:
            adjusted["equity_value"] = float(adjusted["equity_value"]) * (1.0 - haircut)
            adjusted["quality_haircut"] = haircut
        scenarios[name] = adjusted
    if scenarios:
        out["scenarios"] = scenarios
        base = scenarios.get("base") or {}
        if base.get("equity_value") is not None:
            out["equity_value"] = base["equity_value"]
    out["quality_downgrade"] = {
        "from": cur,
        "to": out["applicability"],
        "haircut": haircut,
        "signals": [signal.get("signal_id") for signal in high],
    }
    note = out.get("note") or ""
    extra = (
        f"财务质量降级：适用性 {cur}→{out['applicability']}，"
        f"股权价值折价 {haircut:.0%}"
    )
    out["note"] = f"{note}；{extra}" if note else extra
    return out


def apply_quality_to_pe(
    pe_model: dict[str, Any],
    quality: dict[str, Any] | None,
) -> dict[str, Any]:
    """C6-3：高质量风险信号 → PE 适用性降级（并可轻折价）。"""
    if not pe_model or pe_model.get("status") != "PASS":
        return pe_model
    high = _high_quality_signals(quality)
    if not high:
        return pe_model
    return _quality_adjusted_model(pe_model, high)
