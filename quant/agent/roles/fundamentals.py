"""Fundamentals analyst: valuation vs quality, PE=0 explicit degrade."""
from __future__ import annotations

from ._templates import pick, thr, verdicts
from .base import AnalystReport, BaseAnalyst, ResearchContext
from .verdict import format_verdict, zh_case, zh_role


def _valuation_signals(
    pe: float,
    pb: float,
    roe: float,
) -> tuple[list[str], list[str], bool, bool, bool]:
    signals: list[str] = []
    risks: list[str] = []
    pe_ok = pe > 0
    pb_ok = pb > 0
    valuation_missing = (not pe_ok) and (not pb_ok)
    pe_cheap = thr("fundamentals_thresholds", "pe_cheap", 15)
    pe_exp = thr("fundamentals_thresholds", "pe_expensive", 50)
    pe_q = thr("fundamentals_thresholds", "pe_quality_max", 25)
    roe_s = thr("fundamentals_thresholds", "roe_strong", 15)
    pb_q = thr("fundamentals_thresholds", "pb_quality_max", 1.5)
    roe_pb = thr("fundamentals_thresholds", "roe_for_pb", 10)
    if not pe_ok or not pb_ok:
        risks.append("valuation_unavailable")
        signals.append("valuation_degraded")
    if valuation_missing:
        risks.append("skip_absolute_valuation")

    if pe_ok:
        if pe < pe_cheap:
            signals.append("undervalued_low_pe")
        elif pe > pe_exp:
            signals.append("overvalued_high_pe")
            risks.append("valuation_risk")
        if roe > roe_s and pe < pe_q:
            signals.append("quality_at_reasonable_pe")
    if pb_ok and pb < pb_q and roe > roe_pb:
        signals.append("low_pb_with_quality")
    return signals, risks, pe_ok, pb_ok, valuation_missing


def _quality_signals(
    roe: float,
    growth: float,
    debt: float,
) -> tuple[list[str], list[str]]:
    signals: list[str] = []
    risks: list[str] = []
    roe_s = thr("fundamentals_thresholds", "roe_strong", 15)
    roe_w = thr("fundamentals_thresholds", "roe_weak", 5)
    growth_h = thr("fundamentals_thresholds", "growth_high", 20)
    debt_h = thr("fundamentals_thresholds", "debt_high", 70)
    if roe > roe_s:
        signals.append("strong_profitability")
    elif roe < roe_w:
        signals.append("weak_profitability")
        risks.append("earnings_quality_risk")

    if growth > growth_h:
        signals.append("high_growth")
    elif growth < 0:
        signals.append("revenue_decline")
        risks.append("growth_risk")

    if debt > debt_h:
        risks.append("high_leverage")
    return signals, risks


def _fundamental_score(
    pe: float,
    roe: float,
    growth: float,
    pe_ok: bool,
    valuation_missing: bool,
    structure_role: str,
) -> tuple[float, list[str]]:
    score = 0.5
    pe_cheap = thr("fundamentals_thresholds", "pe_cheap", 15)
    pe_exp = thr("fundamentals_thresholds", "pe_expensive", 50)
    roe_s = thr("fundamentals_thresholds", "roe_strong", 15)
    roe_w = thr("fundamentals_thresholds", "roe_weak", 5)
    growth_h = thr("fundamentals_thresholds", "growth_high", 20)
    if pe_ok:
        score += 0.1 if pe < pe_cheap else (-0.1 if pe > pe_exp else 0)
    score += 0.1 if roe > roe_s else (-0.1 if roe < roe_w else 0)
    score += 0.1 if growth > growth_h else (-0.1 if growth < 0 else 0)
    if not pe_ok:
        score = max(0.25, score - 0.05)
    if valuation_missing:
        score = max(0.2, score - 0.15)

    signals: list[str] = []
    if structure_role == "follower":
        score = max(0.2, score - 0.1)
        signals.append("fundamentals_downweighted_follower")
    return max(0.0, min(1.0, score)), signals


def _fund_judgment_key(
    pe: float,
    roe: float,
    growth: float,
    pe_ok: bool,
    valuation_missing: bool,
) -> str:
    pe_cheap = thr("fundamentals_thresholds", "pe_cheap", 15)
    pe_exp = thr("fundamentals_thresholds", "pe_expensive", 50)
    roe_s = thr("fundamentals_thresholds", "roe_strong", 15)
    roe_w = thr("fundamentals_thresholds", "roe_weak", 5)
    if valuation_missing:
        jkey = "valuation_missing"
    elif pe_ok and pe > pe_exp and (growth < 10 or roe < 10):
        jkey = "expensive_weak"
    elif pe_ok and pe < pe_cheap and roe > roe_s and growth > 0:
        jkey = "cheap_quality"
    elif pe_ok and pe_cheap <= pe <= pe_exp and roe >= 10:
        jkey = "neutral_ok"
    elif growth < 0 and roe < roe_w:
        jkey = "deteriorating"
    else:
        jkey = "mixed"
    return jkey


def _fund_angle_key(
    structure_role: str,
    case_type: str,
    peg: float | None,
) -> str:
    peg_rich = thr("fundamentals_thresholds", "peg_rich", 2.5)
    peg_cheap = thr("fundamentals_thresholds", "peg_cheap", 1.0)
    if structure_role == "follower":
        return "follower"
    if case_type == "theme_beta":
        return "theme_beta"
    if peg is not None and peg > peg_rich:
        return "peg_rich"
    if peg is not None and 0 < peg < peg_cheap:
        return "peg_cheap"
    return "default"


def _fund_verdict(
    *,
    pe: float,
    pb: float,
    roe: float,
    growth: float,
    debt: float,
    pe_ok: bool,
    pb_ok: bool,
    valuation_missing: bool,
    structure_role: str,
    case_type: str,
    peg: float | None,
) -> tuple[str, str, str, str]:
    role = zh_role(structure_role)
    case_zh = zh_case(case_type)
    verdict = verdicts("fundamentals")
    extra = verdict.get("angle_extra") or {}
    pe_exp = thr("fundamentals_thresholds", "pe_expensive", 50)
    debt_h = thr("fundamentals_thresholds", "debt_high", 70)
    jkey = _fund_judgment_key(pe, roe, growth, pe_ok, valuation_missing)
    judgment = pick(verdict.get("judgment") or {}, jkey)

    pe_txt = f"{pe:.1f}" if pe_ok else "不可用"
    pb_txt = f"{pb:.1f}" if pb_ok else "不可用"
    peg_txt = f"{peg:.2f}" if peg is not None else "不可算"
    evidence = (
        f"PE={pe_txt}，PB={pb_txt}，PEG≈{peg_txt}；"
        f"ROE={roe:.1f}%，营收增速={growth:.1f}%，资产负债率={debt:.1f}%；"
        f"身份={case_zh}/{role}"
    )

    angle_key = _fund_angle_key(structure_role, case_type, peg)
    angle = pick(verdict.get("angle") or {}, angle_key)

    if debt > debt_h:
        angle += pick(extra, "high_debt")
    if valuation_missing:
        angle += pick(extra, "valuation_missing")

    invalidation_key = "expensive" if (pe_ok and pe > pe_exp) else "default"
    invalidation = pick(verdict.get("invalidation") or {}, invalidation_key)
    return judgment, evidence, angle, invalidation


class FundamentalsAnalyst(BaseAnalyst):
    """Evaluates valuation and quality; degrades when PE/PB unusable."""

    role = "fundamentals"
    description = "Fundamental analyst with relative-valuation awareness"

    def system_prompt(self) -> str:
        return (
            "你是卖方/买方交叉的基本面分析师，按「判断-依据-角度-失效」写结论。"
            "估值与质量必须分家；字段异常时明确降级，禁止把缺失说成低估。"
            "跟风股下调基本面权重。请用中文给出判断。"
        )

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        f = context.fundamentals
        return (
            f"标的: {context.symbol}\n"
            f"身份: {context.case}\n"
            f"市盈率: {f.get('pe_ratio', 'N/A')}\n"
            f"市净率: {f.get('pb_ratio', 'N/A')}\n"
            f"ROE: {f.get('roe', 'N/A')}%\n"
            f"营收增速: {f.get('revenue_growth', 'N/A')}%\n"
            f"资产负债比: {f.get('debt_to_equity', 'N/A')}%\n"
            f"规则信号: {report.signals}\n\n"
            f"请用中文评估：PE 是否被增长消化（结合 PEG）？"
            f"与同行业公司相比处于什么水平？盈利是否可持续，是否依赖一次性损益？"
            f"负债是否符合行业特征？字段是否可信？"
        )

    def analyze(self, context: ResearchContext) -> AnalystReport:
        f = context.fundamentals
        case = dict(context.case or {})
        if not f:
            return AnalystReport(
                role=self.role,
                summary="暂无基本面数据",
                confidence=0.0,
                risks=["missing_fundamentals"],
            )

        pe = float(f.get("pe_ratio", 0) or 0)
        pb = float(f.get("pb_ratio", 0) or 0)
        roe = float(f.get("roe", 0) or 0)
        growth = float(f.get("revenue_growth", 0) or 0)
        debt = float(f.get("debt_to_equity", 0) or 0)

        signals, risks, pe_ok, pb_ok, valuation_missing = _valuation_signals(
            pe, pb, roe,
        )
        field_anomaly = valuation_missing

        quality_signals, quality_risks = _quality_signals(roe, growth, debt)
        signals.extend(quality_signals)
        risks.extend(quality_risks)

        structure_role = str(case.get("structure_role") or "standalone")
        case_type = str(case.get("case_type") or "trend")
        score, role_signals = _fundamental_score(
            pe, roe, growth, pe_ok, valuation_missing, structure_role,
        )
        signals.extend(role_signals)

        peg = None
        if pe_ok and growth > 0:
            peg = pe / growth

        judgment, evidence, angle, invalidation = _fund_verdict(
            pe=pe,
            pb=pb,
            roe=roe,
            growth=growth,
            debt=debt,
            pe_ok=pe_ok,
            pb_ok=pb_ok,
            valuation_missing=valuation_missing,
            structure_role=structure_role,
            case_type=case_type,
            peg=peg,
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
            confidence=score,
            signals=signals,
            risks=risks,
            data={
                "pe": pe if pe_ok else None,
                "pb": pb if pb_ok else None,
                "roe": roe,
                "growth": growth,
                "debt": debt,
                "peg": peg,
                "field_anomaly": field_anomaly,
                "valuation_missing": valuation_missing,
                "structure_role": structure_role,
                "verdict": judgment,
            },
        )
