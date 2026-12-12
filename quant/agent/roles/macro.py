"""Macro analyst: regime tags with simple industry-beta sensitivity."""

from __future__ import annotations

from typing import Any

from ._templates import pick, tax, thr, verdicts
from .base import AnalystReport, BaseAnalyst, ResearchContext
from .verdict import format_verdict, zh_beta, zh_lifecycle, zh_role


def _industry_beta(case: dict[str, Any], theme_ctx: dict[str, Any]) -> str:
    text = " ".join(
        [
            str(case.get("theme_label") or ""),
            str(theme_ctx.get("theme_name") or ""),
            str(theme_ctx.get("role_zh") or ""),
        ]
    )
    high = tax().get("high_beta_theme_keywords") or []
    defensive = tax().get("defensive_theme_keywords") or []
    if any(k in text for k in high):
        return "high_beta"
    if any(k in text for k in defensive):
        return "defensive"
    return "balanced"


def _macro_verdict(
    *,
    cpi: float | None,
    pmi: float | None,
    lpr: float | None,
    fx: float | None,
    beta: str,
    signals: list[str],
    risks: list[str],
    theme_label: str,
    structure_role: str,
    lifecycle: str,
) -> tuple[str, str, str, str]:
    beta_zh = zh_beta(beta)
    theme = theme_label or "所属行业"
    role = zh_role(structure_role)
    lc = zh_lifecycle(lifecycle)
    v = verdicts("macro")
    jmap, amap = v.get("judgment") or {}, v.get("angle") or {}
    extra = v.get("angle_extra") or {}
    ctx = {
        "theme": theme,
        "beta_zh": beta_zh,
        "role": role,
        "risk_count": len(risks),
    }

    if "high_beta_macro_headwind" in risks:
        judgment = pick(jmap, "high_beta_headwind", **ctx)
    elif (
        "manufacturing_expansion" in signals
        and "accommodative_monetary_policy" in signals
    ):
        judgment = pick(jmap, "easy_liquidity", **ctx)
    elif "deflation_risk" in risks:
        judgment = pick(jmap, "deflation", **ctx)
    elif "inflation_pressure" in risks:
        judgment = pick(jmap, "inflation", **ctx)
    elif not risks:
        judgment = pick(jmap, "friendly", **ctx)
    else:
        judgment = pick(jmap, "risks", **ctx)

    def formatted(value: float | None, digits: int) -> str:
        return f"{value:.{digits}f}" if value is not None else "N/A"

    evidence = (
        f"CPI={formatted(cpi, 1)}%，PMI={formatted(pmi, 1)}，"
        f"LPR={formatted(lpr, 2)}%，USD/CNY={formatted(fx, 2)}；"
        f"行业β={beta_zh}；题材{theme}/{role}"
        + (f"/{lc}" if lc else "")
        + f"；风险项{len(risks)}"
    )

    angle = pick(amap, beta if beta in amap else "balanced", **ctx)
    fx_thr = thr("macro_thresholds", "fx_depreciation", 7.3)
    if fx is not None and fx > fx_thr:
        angle += pick(extra, "fx")
    if lc in ("发酵", "启动"):
        angle += pick(extra, "early_lifecycle")

    invalidation = str(v.get("invalidation") or "")
    return judgment, evidence, angle, invalidation


def _number(macro: dict[str, Any], name: str) -> float | None:
    value = macro.get(name)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _macro_signals(
    *,
    cpi: float | None,
    pmi: float | None,
    lpr: float | None,
    fx: float | None,
    beta: str,
) -> tuple[list[str], list[str]]:
    signals: list[str] = []
    risks: list[str] = []
    pmi_expand = thr("macro_thresholds", "pmi_expand", 50)
    cpi_high = thr("macro_thresholds", "cpi_high", 3.0)
    cpi_def = thr("macro_thresholds", "cpi_deflation", 0)
    lpr_max = thr("macro_thresholds", "lpr_accommodative_max", 3.5)
    fx_thr = thr("macro_thresholds", "fx_depreciation", 7.3)

    if pmi is not None:
        if pmi >= pmi_expand:
            signals.append("manufacturing_expansion")
        else:
            signals.append("manufacturing_contraction")
            risks.append("economic_slowdown")
            if beta == "high_beta":
                risks.append("high_beta_macro_headwind")
                signals.append("macro_negative_for_high_beta")
            elif beta == "defensive":
                signals.append("defensive_relative_shelter")

    if cpi is not None:
        if cpi > cpi_high:
            risks.append("inflation_pressure")
        elif cpi < cpi_def:
            risks.append("deflation_risk")

    if lpr is not None and 0 < lpr < lpr_max:
        signals.append("accommodative_monetary_policy")
        if beta == "high_beta":
            signals.append("liquidity_supports_high_beta")

    if fx is not None and fx > fx_thr:
        risks.append("currency_depreciation")
    return signals, risks


class MacroAnalyst(BaseAnalyst):
    """Assesses macro regime and maps lightly to industry beta."""

    role = "macro"
    description = "Macro analyst with industry-beta sensitivity"

    def system_prompt(self) -> str:
        return (
            "你是宏观策略分析师，按「判断-依据-角度-失效」写结论。"
            "评估 CPI/PMI/LPR/汇率，并结合行业β判断对个股的含义。"
            "宏观是仓位约束，不是买点。请用中文回答。"
        )

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        m = context.macro
        return (
            f"标的: {context.symbol}\n"
            f"身份: {context.case}\n"
            f"行业β: {report.data.get('industry_beta', 'N/A')}\n"
            f"CPI: {m.get('cpi_yoy', 'N/A')}%\n"
            f"PMI: {m.get('pmi', 'N/A')}\n"
            f"一年期 LPR: {m.get('lpr_1y', 'N/A')}%\n"
            f"美元兑人民币: {m.get('usd_cny', 'N/A')}\n"
            f"规则信号: {report.signals}\n\n"
            f"请用中文解读宏观对该股/板块的含义。"
        )

    def analyze(self, context: ResearchContext) -> AnalystReport:
        m = context.macro
        case = dict(context.case or {})
        theme_ctx = dict(context.theme_ctx or {})
        if not m:
            return AnalystReport(
                role=self.role,
                summary="暂无宏观数据",
                confidence=0.0,
                risks=["missing_macro"],
            )

        cpi = _number(m, "cpi_yoy")
        pmi = _number(m, "pmi")
        lpr = _number(m, "lpr_1y")
        fx = _number(m, "usd_cny")
        beta = _industry_beta(case, theme_ctx)
        signals, risks = _macro_signals(
            cpi=cpi, pmi=pmi, lpr=lpr, fx=fx, beta=beta,
        )
        confidence = max(0.3, 0.8 - len(risks) * 0.12)

        judgment, evidence, angle, invalidation = _macro_verdict(
            cpi=cpi,
            pmi=pmi,
            lpr=lpr,
            fx=fx,
            beta=beta,
            signals=signals,
            risks=risks,
            theme_label=str(
                case.get("theme_label") or theme_ctx.get("theme_name") or ""
            ),
            structure_role=str(case.get("structure_role") or "standalone"),
            lifecycle=str(case.get("lifecycle") or theme_ctx.get("lifecycle") or ""),
        )
        summary = format_verdict(
            judgment=judgment,
            evidence=evidence,
            angle=angle,
            invalidation=invalidation,
        )

        return AnalystReport(
            role=self.role,
            summary=summary,
            confidence=confidence,
            signals=signals,
            risks=risks,
            data={
                "cpi": cpi,
                "pmi": pmi,
                "lpr": lpr,
                "fx": fx,
                "industry_beta": beta,
                "verdict": judgment,
            },
        )
