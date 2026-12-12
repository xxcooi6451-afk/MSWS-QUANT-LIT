"""Risk analyst: vol/DD with case_type and structure-aware position envelope."""
from __future__ import annotations

from typing import Any

from ._templates import pick, thr, verdicts
from .base import AnalystReport, BaseAnalyst, ResearchContext
from .verdict import format_verdict, pct, zh_case, zh_role


def _price_risk_metrics(closes: list[float]) -> tuple[float, float, int] | None:
    returns = [
        (closes[i] - closes[i - 1]) / closes[i - 1]
        for i in range(1, len(closes))
        if closes[i - 1] > 0
    ]
    if not returns:
        return None

    mean_return = sum(returns) / len(returns)
    variance = sum((r - mean_return) ** 2 for r in returns) / len(returns)
    annual_vol = variance ** 0.5 * (252 ** 0.5)

    peak = closes[0]
    max_dd = 0.0
    for close in closes:
        if close > peak:
            peak = close
        drawdown = (peak - close) / peak if peak > 0 else 0
        max_dd = max(max_dd, drawdown)

    limit_up_n = sum(1 for r in returns if r >= 0.095)
    return annual_vol, max_dd, limit_up_n


def _market_risk_signals(
    annual_vol: float,
    max_dd: float,
    limit_up_n: int,
) -> tuple[list[str], list[str]]:
    signals: list[str] = []
    risks: list[str] = []
    high_vol = thr("risk_thresholds", "high_vol", 0.5)
    low_vol = thr("risk_thresholds", "low_vol", 0.2)
    severe_dd = thr("risk_thresholds", "severe_dd", 0.3)
    limit_n = int(thr("risk_thresholds", "limit_up_days", 3))
    if annual_vol > high_vol:
        risks.append("high_volatility")
        signals.append("reduce_position")
    elif annual_vol < low_vol:
        signals.append("low_volatility")

    if max_dd > severe_dd:
        risks.append("severe_drawdown_history")
    if limit_up_n >= limit_n:
        risks.append("limit_up_gap_risk")
        signals.append("reduce_position")
    return signals, risks


def _position_envelope(
    annual_vol: float,
    case: dict[str, Any],
) -> tuple[float, float, str, str, list[str], list[str]]:
    suggested_max_pos = max(0.05, min(0.20, 0.10 / max(annual_vol, 0.01)))
    stop = thr("risk_thresholds", "default_stop", 0.05)
    case_type = str(case.get("case_type") or "trend")
    structure_role = str(case.get("structure_role") or "standalone")
    signals: list[str] = []
    risks: list[str] = []

    if case_type == "risk_off":
        suggested_max_pos = min(suggested_max_pos, 0.05)
        stop = thr("risk_thresholds", "risk_off_stop", 0.03)
        signals.append("risk_off_envelope")
    elif case_type == "event":
        suggested_max_pos = min(suggested_max_pos, 0.10)
        stop = thr("risk_thresholds", "event_stop", 0.04)
    elif case_type == "theme_beta":
        suggested_max_pos = min(suggested_max_pos, 0.12)

    if structure_role == "follower":
        suggested_max_pos = min(suggested_max_pos, 0.08)
        risks.append("follower_liquidity_risk")
        signals.append("reduce_position")
    return suggested_max_pos, stop, case_type, structure_role, signals, risks


def _risk_verdict(
    *,
    annual_vol: float,
    max_dd: float,
    limit_up_n: int,
    suggested_max_pos: float,
    stop: float,
    case_type: str,
    structure_role: str,
    horizon: int,
    kill: str,
    signals: list[str],
) -> tuple[str, str, str, str]:
    role = zh_role(structure_role)
    case_zh = zh_case(case_type)
    v = verdicts("risk")
    jmap = v.get("judgment") or {}
    amap = v.get("angle") or {}
    high_vol = thr("risk_thresholds", "high_vol", 0.5)
    severe_dd = thr("risk_thresholds", "severe_dd", 0.3)
    limit_n = int(thr("risk_thresholds", "limit_up_days", 3))
    ctx = {
        "case_zh": case_zh,
        "role": role,
        "horizon": horizon,
        "stop_pct": pct(stop, 0),
    }

    if "reduce_position" in signals and annual_vol > high_vol:
        judgment = pick(jmap, "high_vol_reduce", **ctx)
    elif case_type == "risk_off":
        judgment = pick(jmap, "risk_off", **ctx)
    elif limit_up_n >= limit_n:
        judgment = pick(jmap, "limit_up_gap", **ctx)
    elif "low_volatility" in signals:
        judgment = pick(jmap, "low_vol", **ctx)
    else:
        judgment = pick(jmap, "default", **ctx)

    evidence = (
        f"年化波动{pct(annual_vol)}，最大回撤{pct(max_dd)}，涨停日≈{limit_up_n}；"
        f"建议仓位≤{pct(suggested_max_pos, 1)}，止损{pct(stop, 0)}；"
        f"持有窗{horizon}日；身份{case_zh}/{role}"
    )

    if structure_role == "follower":
        angle = pick(amap, "follower", **ctx)
    elif max_dd > severe_dd:
        angle = pick(amap, "deep_dd", **ctx)
    elif case_type == "theme_beta":
        angle = pick(amap, "theme_beta", **ctx)
    else:
        angle = pick(amap, "default", **ctx)

    invalidation = kill or "关键假设被证伪必须清仓，不允许把止损改成观察。"
    if not invalidation.endswith("。"):
        invalidation += "。"
    invalidation += pick(
        {"x": str(v.get("invalidation_suffix") or "")}, "x", **ctx,
    )
    return judgment, evidence, angle, invalidation


class RiskAnalyst(BaseAnalyst):
    """Evaluates volatility/drawdown; binds size to research identity."""

    role = "risk"
    description = "Risk analyst with case-aware position sizing"

    def system_prompt(self) -> str:
        return (
            "你是交易台风险官，按「判断-依据-角度-失效」写结论。"
            "评估波动、回撤，并结合研究身份（跟风/事件/风险回避）给出仓位信封与失效条件。"
            "请用中文回答。"
        )

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        return (
            f"标的: {context.symbol}\n"
            f"身份: {context.case}\n"
            f"年化波动: {report.data.get('annual_volatility', 'N/A')}\n"
            f"最大回撤: {report.data.get('max_drawdown', 'N/A')}\n"
            f"建议最大仓位: {report.data.get('suggested_max_position_pct', 'N/A')}\n"
            f"规则风险: {report.risks}\n\n"
            f"请用中文补充：波动率未捕捉的尾部风险（监管、业绩、流动性）是什么？"
            f"集中持仓下仓位是否适当？可采用哪些对冲？失效条件是什么？"
        )

    def analyze(self, context: ResearchContext) -> AnalystReport:
        if not context.bars:
            return AnalystReport(
                role=self.role,
                summary="暂无数据，无法评估风险",
                confidence=0.0,
                risks=["missing_data"],
            )

        case = dict(context.case or {})
        closes = [float(b.get("close", 0)) for b in context.bars]
        metrics = _price_risk_metrics(closes)
        if metrics is None:
            return AnalystReport(
                role=self.role,
                summary="历史样本不足，无法计算风险",
                confidence=0.0,
                risks=["insufficient_history"],
            )
        annual_vol, max_dd, limit_up_n = metrics
        signals, risks = _market_risk_signals(annual_vol, max_dd, limit_up_n)
        position, stop, case_type, structure_role, size_signals, size_risks = (
            _position_envelope(annual_vol, case)
        )
        suggested_max_pos = position
        signals.extend(size_signals)
        risks.extend(size_risks)

        kill = str(case.get("kill_criteria") or "")
        horizon = int(case.get("holding_horizon_days") or 5)

        judgment, evidence, angle, invalidation = _risk_verdict(
            annual_vol=annual_vol,
            max_dd=max_dd,
            limit_up_n=limit_up_n,
            suggested_max_pos=suggested_max_pos,
            stop=stop,
            case_type=case_type,
            structure_role=structure_role,
            horizon=horizon,
            kill=kill,
            signals=signals,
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
            confidence=0.8,
            signals=signals,
            risks=risks,
            data={
                "annual_volatility": round(annual_vol, 4),
                "max_drawdown": round(max_dd, 4),
                "suggested_max_position_pct": round(suggested_max_pos, 3),
                "suggested_stop_loss_pct": stop,
                "limit_up_days": limit_up_n,
                "holding_horizon_days": horizon,
                "kill_criteria": kill,
                "case_type": case_type,
                "structure_role": structure_role,
                "verdict": judgment,
            },
        )
