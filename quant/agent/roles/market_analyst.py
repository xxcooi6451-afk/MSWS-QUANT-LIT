"""Market analyst: price structure + theme/lifecycle context."""
from __future__ import annotations

from typing import Any

from ..roles.base import AnalystReport, BaseAnalyst, ResearchContext
from ._templates import pick, thr, verdicts
from .verdict import (
    closes_of,
    format_verdict,
    ma,
    num,
    pct,
    ret_n,
    volumes_of,
    window_range,
    zh_lifecycle,
    zh_role,
)


def _price_signals(
    context: ResearchContext,
) -> tuple[float, float, float, float, list[str], list[str], dict[str, Any]]:
    closes = closes_of(context.bars)
    vols = volumes_of(context.bars)
    high = max(closes) if closes else 0.0
    low = min(closes) if closes else 0.0
    current = closes[-1] if closes else 0.0
    signals: list[str] = []
    risks: list[str] = []
    range_pos = 0.5
    win_s = int(thr("market_thresholds", "range_window_short", 20))
    win_l = int(thr("market_thresholds", "range_window_long", 60))
    hi60, lo60, pos60 = window_range(closes, win_l)
    hi20, lo20, pos20 = window_range(closes, win_s)
    near_high = thr("market_thresholds", "near_high", 0.8)
    near_low = thr("market_thresholds", "near_low", 0.2)

    if len(closes) >= win_s:
        recent_avg = sum(closes[-5:]) / 5
        longer_avg = sum(closes[-win_s:]) / win_s
        if recent_avg > longer_avg:
            signals.append("short_term_uptrend")
        elif recent_avg < longer_avg:
            signals.append("short_term_downtrend")
            risks.append("downward_momentum")

    # 近端区间为主，避免全样本极值把「低位」说死
    range_pos = pos60 if len(closes) >= win_s else (
        (current - low) / (high - low) if high > low else 0.5
    )
    if high > low:
        if range_pos > near_high:
            signals.append("near_high")
        elif range_pos < near_low:
            signals.append("near_low")
            risks.append("potential_breakdown")

    for name, value in context.factor_values.items():
        if not isinstance(value, (int, float)):
            continue
        if value > 0:
            signals.append(f"factor_{name}_positive")
        elif value < 0:
            signals.append(f"factor_{name}_negative")

    extras = {
        "hi60": hi60,
        "lo60": lo60,
        "pos60": pos60,
        "hi20": hi20,
        "lo20": lo20,
        "pos20": pos20,
        "ma5": ma(closes, 5),
        "ma20": ma(closes, 20),
        "ret5": ret_n(closes, 5),
        "ret20": ret_n(closes, 20),
        "vol_ratio": None,
    }
    if len(vols) >= win_s and sum(vols[-win_s:]) > 0:
        extras["vol_ratio"] = vols[-1] / (sum(vols[-win_s:]) / float(win_s))

    return current, high, low, range_pos, signals, risks, extras


def _theme_signals(
    case: dict[str, Any],
    theme: dict[str, Any],
    range_pos: float,
    price_signals: list[str],
) -> tuple[str, str, list[str], list[str]]:
    structure_role = str(case.get("structure_role") or "standalone")
    lifecycle = str(case.get("lifecycle") or theme.get("lifecycle") or "")
    signals: list[str] = []
    risks: list[str] = []

    if structure_role == "follower":
        signals.append("structure_follower")
        if "short_term_downtrend" in price_signals or range_pos < 0.3:
            risks.append("follower_lag_risk")
    elif structure_role == "leader":
        signals.append("structure_leader")
    elif structure_role == "core":
        signals.append("structure_core")

    if lifecycle in ("fade", "diverge", "退潮", "分歧"):
        risks.append("theme_lifecycle_weak")
        signals.append("theme_lifecycle_caution")
    elif lifecycle in ("ferment", "ignite", "发酵", "启动"):
        signals.append("theme_lifecycle_supportive")

    return structure_role, lifecycle, signals, risks


def _market_trend_keys(signals: list[str], extras: dict[str, Any]) -> tuple[str, str]:
    down = "short_term_downtrend" in signals
    up = "short_term_uptrend" in signals
    near_low = "near_low" in signals
    near_high = "near_high" in signals
    vol_ratio = extras.get("vol_ratio")
    heavy = vol_ratio is not None and vol_ratio > thr(
        "market_thresholds", "vol_heavy", 1.4,
    )

    if down and near_low:
        jkey = "down_near_low_heavy" if heavy else "down_near_low"
        kkey = "down_near_low"
    elif down and near_high:
        jkey, kkey = "down_near_high", "down_near_high"
    elif up and near_high:
        jkey, kkey = "up_near_high", "up_near_high"
    elif up and near_low:
        jkey, kkey = "up_near_low", "up_near_low"
    elif down:
        jkey, kkey = "down", "down"
    elif up:
        jkey, kkey = "up", "up"
    else:
        jkey, kkey = "neutral", "neutral"
    return jkey, kkey


def _market_angle(
    verdict: dict[str, Any],
    signals: list[str],
    extras: dict[str, Any],
    structure_role: str,
    lifecycle: str,
) -> str:
    amap = verdict.get("angle") or {}
    extra = verdict.get("angle_extra") or {}
    down = "short_term_downtrend" in signals
    vol_ratio = extras.get("vol_ratio")
    dry = vol_ratio is not None and vol_ratio < thr(
        "market_thresholds", "vol_dry", 0.7,
    )
    heavy = vol_ratio is not None and vol_ratio > thr(
        "market_thresholds", "vol_heavy", 1.4,
    )
    lc = zh_lifecycle(lifecycle) or "未标注"
    role = zh_role(structure_role)
    if structure_role == "core" and lifecycle in ("ferment", "ignite", "发酵", "启动"):
        angle = pick(amap, "core_ferment", role=role, lifecycle=lc)
    elif structure_role == "leader" and down:
        angle = pick(amap, "leader_down", role=role, lifecycle=lc)
    elif structure_role == "follower":
        angle = pick(amap, "follower", role=role, lifecycle=lc)
    elif lifecycle in ("fade", "diverge", "退潮", "分歧"):
        angle = pick(amap, "lifecycle_weak", role=role, lifecycle=lc)
    else:
        angle = pick(amap, "default", role=role, lifecycle=lc)

    if dry and down:
        angle += pick(extra, "dry_down")
    elif heavy and down:
        angle += pick(extra, "heavy_down")
    return angle


def _market_judgment(
    signals: list[str],
    extras: dict[str, Any],
    structure_role: str,
    lifecycle: str,
) -> tuple[str, str, str]:
    """选 key，文案来自 ``deploy/data/research/role_verdicts.json``。"""
    verdict = verdicts("market")
    jkey, kkey = _market_trend_keys(signals, extras)
    judgment = pick(verdict.get("judgment") or {}, jkey)
    kill = pick(verdict.get("kill") or {}, kkey)
    angle = _market_angle(verdict, signals, extras, structure_role, lifecycle)
    return judgment, angle, kill


def _evidence_line(
    current: float,
    extras: dict[str, Any],
    high: float,
    low: float,
    theme_label: str,
    structure_role: str,
    lifecycle: str,
    factors: dict[str, Any],
) -> str:
    bits = [
        f"现价{num(current)}",
        f"近20日[{num(extras['lo20'])},{num(extras['hi20'])}]"
        f"位{pct(extras['pos20'], 0)}",
        f"近60日[{num(extras['lo60'])},{num(extras['hi60'])}]"
        f"位{pct(extras['pos60'], 0)}",
        f"长周期参照[{num(low)},{num(high)}]",
    ]
    if extras.get("ma5") is not None and extras.get("ma20") is not None:
        bits.append(f"MA5={num(extras['ma5'])}/MA20={num(extras['ma20'])}")
    if extras.get("ret5") is not None:
        bits.append(f"5日{pct(extras['ret5'])}")
    if extras.get("ret20") is not None:
        bits.append(f"20日{pct(extras['ret20'])}")
    if extras.get("vol_ratio") is not None:
        bits.append(f"量比{num(extras['vol_ratio'], 2)}")
    if theme_label:
        bits.append(
            f"题材{theme_label}/{zh_role(structure_role)}"
            + (f"/{zh_lifecycle(lifecycle)}" if lifecycle else "")
        )
    factor_bits = []
    for name, value in (factors or {}).items():
        if not isinstance(value, (int, float)):
            continue
        if value > 0:
            factor_bits.append(f"{name}偏多")
        elif value < 0:
            factor_bits.append(f"{name}偏空")
    if factor_bits:
        bits.append("因子 " + "、".join(factor_bits[:4]))
    return "；".join(bits)


class MarketAnalyst(BaseAnalyst):
    """Analyzes price trends, range position, and theme-structure context."""

    role = "market"
    description = "Technical analyst with theme structure awareness"

    def system_prompt(self) -> str:
        return (
            "你是技术面/结构分析师，按「判断-依据-角度-失效」写结论。"
            "近端20/60日区间优先于全样本高低；量价不确认就不把低位当买点。"
            "结合题材梯队与生命周期判断趋势是否完整。请用中文回答。"
        )

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        return (
            f"标的: {context.symbol}\n"
            f"身份: {context.case}\n"
            f"题材: {context.theme_ctx}\n"
            f"行情: {len(context.bars)} 根K线\n"
            f"现价: {report.data.get('current', 'N/A')}\n"
            f"区间位置: {report.data.get('range_position', 'N/A')}\n"
            f"规则信号: {report.signals}\n\n"
            f"请用中文解读：价格形态与趋势是否可持续或已衰竭？量价是否确认？"
            f"现价附近的支撑/阻力在哪里？反转风险与失效点是什么？"
            f"相对题材结构位如何？"
        )

    def analyze(self, context: ResearchContext) -> AnalystReport:
        if not context.bars:
            return AnalystReport(
                role=self.role,
                summary="暂无价格数据",
                confidence=0.0,
                risks=["missing_bars"],
            )

        current, high, low, range_pos, signals, risks, extras = _price_signals(context)
        case = dict(context.case or {})
        theme = dict(context.theme_ctx or {})
        structure_role, lifecycle, theme_signals, theme_risks = _theme_signals(
            case, theme, range_pos, signals,
        )
        signals.extend(theme_signals)
        risks.extend(theme_risks)

        conf = 0.7
        if case.get("case_type") in ("trend", "theme_beta"):
            conf = 0.75
        if "theme_lifecycle_weak" in risks:
            conf = max(0.45, conf - 0.15)

        judgment, angle, kill = _market_judgment(
            signals, extras, structure_role, lifecycle,
        )
        evidence = _evidence_line(
            current,
            extras,
            high,
            low,
            str(case.get("theme_label") or theme.get("theme_name") or ""),
            structure_role,
            lifecycle,
            dict(context.factor_values or {}),
        )
        invalidation = kill

        summary = format_verdict(
            judgment=judgment,
            evidence=evidence,
            angle=angle,
            invalidation=invalidation,
        )

        return AnalystReport(
            role=self.role,
            summary=summary,
            confidence=conf,
            signals=signals,
            risks=risks,
            data={
                "current": current,
                "high": high,
                "low": low,
                "range_position": round(range_pos, 3),
                "range_position_20": round(extras["pos20"], 3),
                "range_position_60": round(extras["pos60"], 3),
                "structure_role": structure_role,
                "lifecycle": lifecycle,
                "verdict": judgment,
                "ma5": extras.get("ma5"),
                "ma20": extras.get("ma20"),
                "ret5": extras.get("ret5"),
                "ret20": extras.get("ret20"),
                "vol_ratio": extras.get("vol_ratio"),
            },
        )
