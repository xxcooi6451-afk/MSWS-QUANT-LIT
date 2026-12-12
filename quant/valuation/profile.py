"""企业画像：行业属性 × 商业模式 × 经营阶段（方案第七章首期）。

高负债不再直接等同强周期；分类输出适用/不适用模型列表。
"""
from __future__ import annotations

from typing import Any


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


def _evidence(label: str, detail: str) -> dict[str, str]:
    return {"factor": label, "detail": detail}


def _infer_industry_attr(metrics: dict[str, Any], evidence: list[dict[str, str]]) -> tuple[str, float]:
    """行业属性粗分：周期制造 / 成长制造 / 稳定消费制造 / 重资产公用 / 研发科技 / 待判。"""
    debt = _f(metrics.get("debt_to_asset"), _f(metrics.get("debt_to_equity"), 0.0)) or 0.0
    rev = _f(metrics.get("revenue_growth"), 0.0) or 0.0
    roe = _f(metrics.get("roe"), 0.0) or 0.0
    fixed = _f(metrics.get("fixed_asset_pct"), 0.0) or 0.0
    inv_days = _f(metrics.get("inventory_days"))
    gross = _f(metrics.get("gross_margin_pct"))
    pe = _f(metrics.get("pe_ratio"))

    # 研发亏损优先
    if pe is not None and pe <= 0 and roe < 5:
        evidence.append(_evidence("pe_roe", f"PE={pe}, ROE={roe} → 研发/亏损科技倾向"))
        return "研发科技", 0.55

    if fixed >= 45:
        evidence.append(_evidence("fixed_asset_pct", f"固定资产比重={fixed}% ≥ 45"))
        return "重资产公用", 0.6

    # 周期：库存敏感 + 毛利率偏低或波动代理，而不是仅高负债
    if inv_days is not None and inv_days >= 120 and (gross is None or gross < 25):
        evidence.append(
            _evidence("inventory_gross", f"存货天数={inv_days}, 毛利率={gross} → 周期制造")
        )
        return "周期制造", 0.55

    if roe >= 12 and rev >= 15:
        evidence.append(_evidence("roe_rev", f"ROE={roe}%, 营收增速={rev}% → 成长制造"))
        return "成长制造", 0.65

    if debt >= 55 and inv_days is not None and inv_days >= 90:
        evidence.append(
            _evidence("debt_inv", f"资产负债率={debt}% 且存货天数={inv_days} → 周期制造（杠杆仅作辅证）")
        )
        return "周期制造", 0.5

    evidence.append(_evidence("default", "未触发成长/周期/重资产规则 → 稳定消费制造"))
    return "稳定消费制造", 0.45


def _infer_business_model(metrics: dict[str, Any], evidence: list[dict[str, str]]) -> tuple[str, float]:
    fixed = _f(metrics.get("fixed_asset_pct"), 0.0) or 0.0
    expense = _f(metrics.get("expense_ratio_pct"), 0.0) or 0.0
    debt = _f(metrics.get("debt_to_asset"), _f(metrics.get("debt_to_equity"), 0.0)) or 0.0
    cfo_np = _f(metrics.get("cfo_to_np_pct"))

    if fixed >= 40:
        evidence.append(_evidence("capex_heavy", f"固定资产比重={fixed}% → 资本密集"))
        return "资本密集制造", 0.6
    if expense >= 35 and fixed < 25:
        evidence.append(_evidence("expense_light", f"三项费用比重={expense}% 且固定资产低 → 品牌/轻资产倾向"))
        return "品牌轻资产", 0.5
    if debt >= 60 and (cfo_np is None or cfo_np < 80):
        evidence.append(_evidence("levered_ops", f"资产负债率={debt}% → 杠杆经营"))
        return "杠杆经营", 0.5
    evidence.append(_evidence("std_ops", "默认标准制造/分销"))
    return "标准制造分销", 0.45


def _infer_stage(metrics: dict[str, Any], evidence: list[dict[str, str]]) -> tuple[str, float]:
    rev = _f(metrics.get("revenue_growth"), 0.0) or 0.0
    roe = _f(metrics.get("roe"), 0.0) or 0.0
    pe = _f(metrics.get("pe_ratio"))
    np_parent = _f(metrics.get("np_parent"))

    if (pe is not None and pe <= 0) or (np_parent is not None and np_parent < 0):
        evidence.append(_evidence("loss", "亏损/负PE → 投入期或出清期"))
        return "投入/出清期", 0.55
    if rev >= 20 and roe >= 10:
        evidence.append(_evidence("hyper_growth", f"营收增速={rev}% → 高速扩张期"))
        return "高速扩张期", 0.6
    if rev >= 8:
        evidence.append(_evidence("expand", f"营收增速={rev}% → 扩张期"))
        return "扩张期", 0.55
    if abs(rev) <= 5 and roe >= 8:
        evidence.append(_evidence("mature", "低增速+正ROE → 成熟稳定期"))
        return "成熟稳定期", 0.6
    if rev < -5:
        evidence.append(_evidence("decline", f"营收增速={rev}% → 衰退/调整期"))
        return "衰退调整期", 0.55
    evidence.append(_evidence("stage_default", "默认成熟稳定期"))
    return "成熟稳定期", 0.4


def _primary_from_dims(industry: str, model: str, stage: str, metrics: dict[str, Any]) -> str:
    """映射回方案主类型标签（兼容旧字段）。"""
    pe = _f(metrics.get("pe_ratio"))
    if (industry == "研发科技" or stage == "投入/出清期") and (
        pe is not None and pe <= 0
    ):
        return "研发亏损型"
    if industry == "周期制造":
        return "强周期型"
    if industry == "重资产公用" or model == "资本密集制造":
        return "重资产型"
    if industry == "成长制造" or stage == "高速扩张期":
        return "成长制造型"
    if model == "品牌轻资产":
        return "平台/轻资产型"
    return "稳定成熟型"


def _model_applicability(primary: str, industry: str, stage: str) -> tuple[list[str], list[str]]:
    """适用 / 不适用模型列表（驱动引擎开关的声明清单）。"""
    applicable = ["PB", "REVERSE"]
    inapplicable: list[str] = []

    if primary == "研发亏损型" or stage == "投入/出清期":
        inapplicable.extend(
            [
                "PE",
                "CYCLE_PE",
                "DIVIDEND_A",
                "DIVIDEND_B",
                "DIVIDEND_YIELD",
                "PROFIT_CAP_PROXY",
                "DCF_FORMAL",
                "EV_EBITDA",
            ]
        )
        # 亏损期以资产底线 + 分部加总 + 反向为主
        applicable = ["PB", "SOTP", "REVERSE"]
    elif primary == "强周期型" or industry == "周期制造":
        applicable = [
            "CYCLE_PE",
            "PB",
            "REVERSE",
            "PE",
            "EV_EBITDA",
            "DCF_FORMAL",
            "SOTP",
        ]
        inapplicable = ["DIVIDEND_A", "DIVIDEND_B", "DIVIDEND_YIELD"]
    elif primary == "成长制造型":
        applicable = [
            "PE",
            "PROFIT_CAP_PROXY",
            "DCF_FORMAL",
            "EV_EBITDA",
            "REVERSE",
            "PB",
            "SOTP",
        ]
        inapplicable = ["CYCLE_PE"]
    elif primary == "高分红型":
        applicable = [
            "DIVIDEND_A",
            "DIVIDEND_B",
            "DIVIDEND_YIELD",
            "PE",
            "PB",
            "REVERSE",
            "DCF_FORMAL",
            "SOTP",
        ]
        inapplicable = ["CYCLE_PE", "EV_EBITDA"]
    else:
        applicable = [
            "PE",
            "PB",
            "DIVIDEND_A",
            "DIVIDEND_B",
            "DIVIDEND_YIELD",
            "PROFIT_CAP_PROXY",
            "DCF_FORMAL",
            "EV_EBITDA",
            "SOTP",
            "REVERSE",
        ]
        inapplicable = ["CYCLE_PE"]

    # 去重保序
    def _uniq(xs: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    applicable = _uniq(applicable)
    inapplicable = _uniq([x for x in inapplicable if x not in applicable])
    return applicable, inapplicable


def gate_valuations(
    valuations: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """按画像不适用列表关闭模型（保留原因，禁止 silently PASS）。"""
    inapp = set(profile.get("inapplicable_models") or [])
    out = dict(valuations)
    key_alias = {
        "PROFIT_CAP_PROXY": "DCF",
        "DCF": "DCF",
        "DCF_FORMAL": "DCF_FORMAL",
        "EV_EBITDA": "EV_EBITDA",
        "SOTP": "SOTP",
        "DIVIDEND_YIELD": "DIVIDEND_YIELD",
    }
    extra_keys = {
        "DIVIDEND_YIELD": ("DIVIDEND_A", "DIVIDEND_B", "DIVIDEND_YIELD"),
        "DIVIDEND_A": ("DIVIDEND_A",),
        "DIVIDEND_B": ("DIVIDEND_B",),
        "PROFIT_CAP_PROXY": ("DCF",),
        "DCF_FORMAL": ("DCF_FORMAL",),
        "EV_EBITDA": ("EV_EBITDA",),
        "SOTP": ("SOTP",),
    }
    for code in inapp:
        keys = extra_keys.get(code) or (key_alias.get(code, code),)
        for key in keys:
            if key not in out:
                continue
            model = dict(out[key] or {})
            if model.get("status") in ("PASS", "PROXY"):
                model["status"] = "N/A"
                model["applicability"] = "N/A"
                model["gated_by_profile"] = True
                model["reason"] = (
                    f"企业画像不适用模型 {code}（主类型={profile.get('primary')}；"
                    f"三维={profile.get('dimensions')}）"
                )
                out[key] = model
    return out


def build_company_profile(
    metrics: dict[str, Any],
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """三维画像 + 主类型 + 模型适用清单。"""
    del rules  # 规则阈值后续版本接入；首期用内置启发式
    evidence: list[dict[str, str]] = []
    industry, c1 = _infer_industry_attr(metrics, evidence)
    business, c2 = _infer_business_model(metrics, evidence)
    stage, c3 = _infer_stage(metrics, evidence)
    primary = _primary_from_dims(industry, business, stage, metrics)
    confidence = round((c1 + c2 + c3) / 3.0, 3)
    applicable, inapplicable = _model_applicability(primary, industry, stage)

    tags: list[str] = []
    debt = _f(metrics.get("debt_to_asset"), _f(metrics.get("debt_to_equity")))
    if debt is not None and debt >= 55:
        tags.append("高杠杆")
    inv = _f(metrics.get("inventory_days"))
    if inv is not None and inv >= 120:
        tags.append("高库存敏感")
    if (_f(metrics.get("fixed_asset_pct"), 0.0) or 0.0) >= 40:
        tags.append("高资本开支")
    if primary == "成长制造型":
        tags.append("高成长")

    return {
        "primary": primary,
        "tags": tags,
        "dimensions": {
            "industry_attr": industry,
            "business_model": business,
            "operating_stage": stage,
        },
        "confidence": confidence,
        "evidence": evidence,
        "applicable_models": applicable,
        "inapplicable_models": inapplicable,
        "source": "profile_rule_v1",
        "review_status": "DRAFT",
        "note": "高负债≠强周期；规则初筛待人工确认",
    }
