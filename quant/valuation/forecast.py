"""盈利预测引擎（方案第八章首期）。

六子引擎接口可注入；三情景由业务驱动变量表推导，禁止先定 ±15% 再编故事。
"""
from __future__ import annotations

import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATE_DIR = _ROOT / "deploy" / "data" / "valuation" / "templates"

EngineFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


def _f(v: Any, default: float | None = None) -> float | None:
    if v is None or v == "":
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x != x:  # NaN check
        return default
    return x


def _parse_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml

        data = yaml.safe_load(text) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@lru_cache(maxsize=8)
def load_industry_template(template_id: str) -> dict[str, Any] | None:
    raw = (os.environ.get("VIBE_VALUATION_TEMPLATE_DIR") or "").strip()
    base = Path(raw) if raw else _TEMPLATE_DIR
    path = base / f"{template_id}.yaml"
    if not path.is_file():
        return None
    data = _parse_yaml(path.read_text(encoding="utf-8"))
    return data or None


def select_template_id(profile: dict[str, Any] | None) -> str | None:
    """按画像选择行业模板；未命中则用通用驱动表。"""
    profile = profile or {}
    primary = str(profile.get("primary") or "")
    industry = str((profile.get("dimensions") or {}).get("industry_attr") or "")
    if primary == "强周期型" or industry == "周期制造":
        return "chemical_v1"
    if "消费" in primary or industry in ("稳定消费制造", "品牌消费"):
        return "consumer_v1"
    return None


def _pred_cell(
    value: float | None,
    *,
    source: str,
    method: str,
    confidence: float,
) -> dict[str, Any]:
    return {
        "value": value,
        "source": source,
        "method": method,
        "confidence": confidence,
        "actual": None,
        "error": None,
    }


def engine_revenue(ctx: dict[str, Any], drivers: dict[str, float]) -> dict[str, Any]:
    rev0 = ctx["rev0"]
    vol = float(drivers.get("volume", drivers.get("utilization", 1.0)))
    asp = float(drivers.get("asp", drivers.get("product_price", 1.0)))
    cap = float(drivers.get("capacity", 1.0))
    revenue = rev0 * vol * asp * cap
    return {
        "revenue": _pred_cell(
            revenue,
            source="driver_table",
            method="rev0×volume/util×asp/price×capacity",
            confidence=0.45,
        ),
        "assumptions": [
            f"量/开工指数={vol:.3f}",
            f"价/ASP指数={asp:.3f}",
            f"产能指数={cap:.3f}",
        ],
    }


def engine_cost_gross(ctx: dict[str, Any], drivers: dict[str, float]) -> dict[str, Any]:
    gm0 = ctx["gm0"]
    # 化工：价差压缩 ≈ 售价↑利好、原料↑利空
    price = float(drivers.get("product_price", drivers.get("asp", 1.0)))
    feed = float(drivers.get("feedstock_price", 1.0))
    gm_delta = float(drivers.get("gm_delta", 0.0))
    if "feedstock_price" in drivers or "product_price" in drivers:
        # 价差指数相对 base：粗略映射到毛利率百分点
        spread = price / max(feed, 1e-6)
        gm = max(0.01, min(0.8, gm0 * spread + gm_delta))
        method = "gm0×(price/feedstock)+gm_delta"
    else:
        gm = max(0.01, min(0.8, gm0 + gm_delta))
        method = "gm0+gm_delta"
    return {
        "gross_margin": _pred_cell(gm, source="driver_table", method=method, confidence=0.4),
        "assumptions": [f"毛利率={gm:.1%}（基期 {gm0:.1%}）"],
    }


def engine_opex(ctx: dict[str, Any], drivers: dict[str, float]) -> dict[str, Any]:
    opex0 = ctx["opex0"]
    opex_delta = float(drivers.get("opex_delta", 0.0))
    inv_pressure = float(drivers.get("industry_inventory", 1.0))
    # 库存压力抬升费用/折价代理
    opex_r = max(0.01, min(0.7, opex0 + opex_delta + max(0.0, inv_pressure - 1.0) * 0.02))
    return {
        "opex_ratio": _pred_cell(
            opex_r,
            source="driver_table",
            method="opex0+opex_delta+inventory_pressure",
            confidence=0.35,
        ),
        "assumptions": [f"费用率={opex_r:.1%}"],
    }


def engine_balance(ctx: dict[str, Any], drivers: dict[str, float]) -> dict[str, Any]:
    """营运资本/负债粗代理（可注入替换）。"""
    rev0 = float(ctx.get("rev0") or 0.0)
    vol = float(drivers.get("volume", drivers.get("utilization", 1.0)))
    # 天数 → 占收入比例粗算（一年 365 天）
    ar_days = float(ctx.get("ar_days") or 60.0)
    inv_days = float(ctx.get("inv_days") or 60.0)
    revenue = rev0 * vol * float(drivers.get("asp", drivers.get("product_price", 1.0)))
    ar = revenue * (ar_days / 365.0)
    inventory = revenue * (inv_days / 365.0)
    # 库存压力抬升存货占用
    inv_pressure = float(drivers.get("industry_inventory", 1.0))
    inventory *= max(0.5, inv_pressure)
    nwc = ar + inventory
    return {
        "status": "PROXY",
        "note": "营运资本≈应收+存货（天数代理）；有息负债待正式三表",
        "items": {
            "ar": _pred_cell(ar, source="proxy", method="rev×ar_days/365", confidence=0.3),
            "inventory": _pred_cell(
                inventory,
                source="proxy",
                method="rev×inv_days/365×inventory_pressure",
                confidence=0.3,
            ),
            "nwc": _pred_cell(nwc, source="derived", method="ar+inventory", confidence=0.25),
        },
        "assumptions": [
            f"应收占用≈{ar:.4g}",
            f"存货占用≈{inventory:.4g}",
            f"NWC≈{nwc:.4g}",
        ],
    }


def engine_cashflow(ctx: dict[str, Any], drivers: dict[str, float]) -> dict[str, Any]:
    """CFO/CAPEX/FCF 粗代理（可注入替换）。"""
    p4 = float(ctx.get("p4") or 0.0)
    cfo_ratio = float(ctx.get("cfo_to_np") or 0.8)  # 默认 CFO≈0.8×利润
    # 景气差时现金含量下降
    inv_pressure = float(drivers.get("industry_inventory", 1.0))
    cfo = p4 * cfo_ratio / max(inv_pressure, 0.8)
    # CAPEX：产能扩张时抬升；缺正式 CAPEX 用固定资产比重代理
    cap_idx = float(drivers.get("capacity", 1.0))
    fixed_pct = float(ctx.get("fixed_asset_pct") or 30.0) / 100.0
    capex = abs(p4) * max(0.05, fixed_pct * 0.25) * max(1.0, cap_idx)
    fcf = cfo - capex
    return {
        "status": "PROXY",
        "note": "CFO/CAPEX 为利润与产能指数代理，非正式现金流量表",
        "items": {
            "cfo": _pred_cell(
                cfo, source="proxy", method="P4×cfo_to_np/inventory_pressure", confidence=0.3
            ),
            "capex": _pred_cell(
                capex,
                source="proxy",
                method="|P4|×fixed_asset_proxy×capacity",
                confidence=0.25,
            ),
            "fcf": _pred_cell(fcf, source="derived", method="cfo-capex", confidence=0.25),
        },
        "assumptions": [
            f"CFO≈{cfo:.4g}",
            f"CAPEX≈{capex:.4g}",
            f"FCF≈{fcf:.4g}",
        ],
    }


def engine_net_profit(
    ctx: dict[str, Any],
    drivers: dict[str, float],
    *,
    revenue: float,
    gross_margin: float,
    opex_ratio: float,
) -> dict[str, Any]:
    del ctx, drivers
    gp = revenue * gross_margin
    opex = revenue * opex_ratio
    np_raw = gp - opex
    return {
        "np_raw": _pred_cell(
            np_raw,
            source="derived",
            method="revenue×gm - revenue×opex_ratio",
            confidence=0.4,
        ),
        "assumptions": [f"毛利={gp:.4g}", f"费用={opex:.4g}"],
    }


_DEFAULT_ENGINES: dict[str, EngineFn] = {
    "revenue": engine_revenue,
    "cost_gross": engine_cost_gross,
    "opex": engine_opex,
    "balance": engine_balance,
    "cashflow": engine_cashflow,
}


def _generic_driver_table() -> dict[str, dict[str, float]]:
    """通用制造驱动表（量价毛利费用），非直接利润缩放。"""
    return {
        "bear": {
            "volume": 0.95,
            "asp": 0.94,
            "gm_delta": -0.015,
            "opex_delta": 0.01,
            "capacity": 1.0,
        },
        "base": {
            "volume": 1.0,
            "asp": 1.0,
            "gm_delta": 0.0,
            "opex_delta": 0.0,
            "capacity": 1.0,
        },
        "bull": {
            "volume": 1.04,
            "asp": 1.05,
            "gm_delta": 0.01,
            "opex_delta": -0.005,
            "capacity": 1.0,
        },
    }


def _base_context(metrics: dict[str, Any], p4: float) -> dict[str, Any]:
    net_m = _f(metrics.get("net_margin_pct"))
    if net_m and net_m > 0:
        rev0 = p4 / (net_m / 100.0)
        rev_src = "P4/(净利率%)"
    else:
        rev0 = p4 / 0.10
        rev_src = "P4/10%（缺净利率，占位）"
    gm0 = (_f(metrics.get("gross_margin_pct"), 25.0) or 25.0) / 100.0
    opex0 = (_f(metrics.get("expense_ratio_pct"), 15.0) or 15.0) / 100.0
    cfo_to_np = _f(metrics.get("cfo_to_np_pct"))
    return {
        "p4": p4,
        "rev0": rev0,
        "rev0_source": rev_src,
        "gm0": gm0,
        "opex0": opex0,
        "ar_days": _f(metrics.get("ar_days"), 60.0) or 60.0,
        "inv_days": _f(metrics.get("inventory_days"), 60.0) or 60.0,
        "cfo_to_np": (cfo_to_np / 100.0) if cfo_to_np is not None else 0.8,
        "fixed_asset_pct": _f(metrics.get("fixed_asset_pct"), 30.0) or 30.0,
    }


def _scenario_from_drivers(
    ctx: dict[str, Any],
    name: str,
    drivers: dict[str, float],
    engines: dict[str, EngineFn],
) -> dict[str, Any]:
    rev_out = engines["revenue"](ctx, drivers)
    gm_out = engines["cost_gross"](ctx, drivers)
    ox_out = engines["opex"](ctx, drivers)
    revenue = float((rev_out.get("revenue") or {}).get("value") or 0.0)
    gm = float((gm_out.get("gross_margin") or {}).get("value") or ctx["gm0"])
    opex_r = float((ox_out.get("opex_ratio") or {}).get("value") or ctx["opex0"])
    np_out = engine_net_profit(
        ctx, drivers, revenue=revenue, gross_margin=gm, opex_ratio=opex_r
    )
    assumptions: list[str] = []
    for block in (rev_out, gm_out, ox_out, np_out):
        assumptions.extend(block.get("assumptions") or [])
    return {
        "name": name,
        "drivers": dict(drivers),
        "revenue": revenue,
        "gross_margin": gm,
        "opex_ratio": opex_r,
        "np_raw": (np_out.get("np_raw") or {}).get("value"),
        "assumptions": assumptions,
        "engine_outputs": {
            "revenue": rev_out,
            "cost_gross": gm_out,
            "opex": ox_out,
            "net_profit": np_out,
            "balance": engines["balance"](ctx, drivers),
            "cashflow": engines["cashflow"](ctx, drivers),
        },
    }


def _anchored_scenarios(
    raw_scenarios: dict[str, Any], scale: float, method: str
) -> dict[str, Any]:
    scenarios: dict[str, Any] = {}
    for name, row in raw_scenarios.items():
        np_v = float(row["np_raw"]) * scale
        scenarios[name] = {
            "np": np_v,
            "np_pred": _pred_cell(
                np_v,
                source=method,
                method="driver_derived×anchor_scale",
                confidence=0.4,
            ),
            "revenue": float(row["revenue"]) * scale,
            "gross_margin": row["gross_margin"],
            "opex_ratio": row["opex_ratio"],
            "drivers": row["drivers"],
            "assumptions": row["assumptions"]
            + [f"锚定系数 scale={scale:.4f} 使 base≈P4"],
            "engine_outputs": row["engine_outputs"],
        }
    return scenarios


def run_forecast(
    profit: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    *,
    engines: dict[str, EngineFn] | None = None,
    horizon_years: int = 3,
) -> dict[str, Any]:
    """生成三情景预测；利润由驱动变量推导后再锚定 base≈P4。"""
    metrics = metrics or {}
    p4 = _f(profit.get("P4_normalized"))
    if p4 is None:
        return {
            "status": "HOLD",
            "reason": "无标准化利润，无法生成三情景",
            "scenarios": {},
            "engines": {},
            "driver_table": {},
        }

    eng = {**_DEFAULT_ENGINES, **(engines or {})}
    template_id = select_template_id(profile)
    template = load_industry_template(template_id) if template_id else None
    if template and isinstance(template.get("scenarios"), dict):
        driver_table = {
            k: {str(dk): float(dv) for dk, dv in (dvmap or {}).items()}
            for k, dvmap in template["scenarios"].items()
        }
        method = f"template:{template_id}"
    else:
        template_id = None
        driver_table = _generic_driver_table()
        method = "generic_driver_table"

    ctx = _base_context(metrics, p4)
    raw_scenarios = {
        name: _scenario_from_drivers(ctx, name, drivers, eng)
        for name, drivers in driver_table.items()
    }
    base_raw = _f((raw_scenarios.get("base") or {}).get("np_raw"))
    if not base_raw or base_raw == 0:
        return {
            "status": "HOLD",
            "reason": "驱动推导净利润失败",
            "scenarios": {},
            "driver_table": driver_table,
        }
    scale = p4 / base_raw
    scenarios = _anchored_scenarios(raw_scenarios, scale, method)

    # T+1…T+N：以 base 情景相对 P4 的隐含增速外推（可审计，非 ML）
    base_np = float((scenarios.get("base") or {}).get("np") or p4)
    implied_g = (base_np / p4) - 1.0 if p4 else 0.0
    # 限制极端；多期路径仍挂驱动假设
    g_clip = max(-0.2, min(0.25, implied_g))
    horizon_path = []
    running = p4
    for year in range(1, max(1, int(horizon_years)) + 1):
        running = running * (1.0 + g_clip)
        horizon_path.append(
            {
                "year": f"T+{year}",
                "np": _pred_cell(
                    running,
                    source=method,
                    method=f"compound(base_implied_g={g_clip:.4f})",
                    confidence=max(0.15, 0.4 - 0.05 * year),
                ),
                "assumptions": [
                    f"隐含增速={g_clip:.2%}（由 base 驱动锚定）",
                    "正式经营预算可覆盖本路径",
                ],
            }
        )

    # 禁止「先定 ±15%」：校验 base 贴近 P4，bear/bull 由驱动产生
    return {
        "status": "PASS",
        "horizon_years": horizon_years,
        "horizon_path": horizon_path,
        "template_id": template_id,
        "method": method,
        "anchor": {
            "p4": p4,
            "scale": scale,
            "rev0": ctx["rev0"],
            "rev0_source": ctx["rev0_source"],
            "implied_g": g_clip,
        },
        "driver_table": driver_table,
        "scenarios": scenarios,
        "engines": {
            "revenue": "engine_revenue",
            "cost_gross": "engine_cost_gross",
            "opex": "engine_opex",
            "balance": "engine_balance(PROXY)",
            "cashflow": "engine_cashflow(PROXY)",
            "net_profit": "engine_net_profit",
        },
        "note": (
            "三情景由驱动变量表推导后锚定 base≈P4；"
            "非先设 ±15% 利润再补故事；"
            "资产负债/现金流为代理子引擎，可注入替换。"
            + (f" 模板={template_id}" if template_id else " 通用制造驱动表")
        ),
    }


def forecast_base_profit(forecast: dict[str, Any] | None) -> float | None:
    """供 PE/DCF 使用的中性情景利润。"""
    if not forecast or forecast.get("status") != "PASS":
        return None
    return _f(((forecast.get("scenarios") or {}).get("base") or {}).get("np"))
