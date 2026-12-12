"""分轨研究结论：行情 / 基本面 / 事件 / 宏观，冲突显式，不揉成单徽章。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .roles.base import AnalystReport

TRACK_KEYS = ("price", "fundamentals", "event", "macro")

_BULL = (
    "buy",
    "bull",
    "positive",
    "up",
    "long",
    "expansion",
    "undervalued",
    "strong",
    "high_growth",
    "accommodative",
)
_BEAR = (
    "sell",
    "bear",
    "negative",
    "down",
    "short",
    "contraction",
    "overvalued",
    "weak",
    "decline",
    "reduce",
    "breakdown",
    "risk",
)


@dataclass
class TrackConclusion:
    """单轨结论。"""

    track: str
    stance: str  # positive | negative | neutral | not_ready
    confidence: float
    weight: float = 0.0
    signals: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    summary: str = ""
    roles: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _polarity(signals: list[str], risks: list[str]) -> tuple[int, int]:
    bull = sum(1 for s in signals if any(w in s.lower() for w in _BULL))
    bear = sum(1 for s in signals if any(w in s.lower() for w in _BEAR))
    bear += sum(1 for r in risks if any(w in r.lower() for w in _BEAR))
    return bull, bear


def _stance_from_counts(bull: int, bear: int, *, has_data: bool) -> str:
    if not has_data:
        return "not_ready"
    if bull > bear:
        return "positive"
    if bear > bull:
        return "negative"
    return "neutral"


def _by_role(reports: list[AnalystReport]) -> dict[str, AnalystReport]:
    return {r.role: r for r in reports}


def _merge_reports(
    reports: list[AnalystReport],
    *,
    track: str,
    weight: float,
) -> TrackConclusion:
    if not reports:
        return TrackConclusion(
            track=track,
            stance="not_ready",
            confidence=0.0,
            weight=weight,
            summary="无可用角色结论",
        )
    signals: list[str] = []
    risks: list[str] = []
    summaries: list[str] = []
    confs: list[float] = []
    roles: list[str] = []
    evidence: dict[str, Any] = {}
    for r in reports:
        roles.append(r.role)
        signals.extend(r.signals or [])
        risks.extend(r.risks or [])
        if r.summary:
            summaries.append(r.summary)
        confs.append(float(r.confidence or 0))
        if isinstance(r.data, dict):
            for key, value in r.data.items():
                if value is None:
                    continue
                evidence[key] = value
        # missing_* 视为无数据
    missing = any(
        any(str(x).startswith("missing_") for x in (r.risks or [])) for r in reports
    ) and all(float(r.confidence or 0) <= 0 for r in reports)
    bull, bear = _polarity(signals, risks)
    stance = _stance_from_counts(bull, bear, has_data=not missing)
    conf = sum(confs) / max(len(confs), 1)
    if stance == "not_ready":
        conf = 0.0
    return TrackConclusion(
        track=track,
        stance=stance,
        confidence=round(conf, 3),
        weight=round(weight, 3),
        signals=signals[:12],
        risks=risks[:12],
        summary="；".join(summaries)[:800],
        roles=roles,
        evidence=evidence,
    )


def build_tracks(
    reports: list[AnalystReport],
    *,
    role_weights: dict[str, float] | None = None,
) -> dict[str, TrackConclusion]:
    """从分析师报告装配四轨结论。"""
    by = _by_role(reports)
    rw = dict(role_weights or {})

    def w(*roles: str) -> float:
        return sum(float(rw.get(r, 0.2)) for r in roles if r in by) or 0.0

    price_roles = [by[r] for r in ("market", "risk") if r in by]
    fund_roles = [by[r] for r in ("fundamentals",) if r in by]
    event_roles = [by[r] for r in ("news",) if r in by]
    macro_roles = [by[r] for r in ("macro",) if r in by]

    raw = {
        "price": _merge_reports(price_roles, track="price", weight=w("market", "risk")),
        "fundamentals": _merge_reports(
            fund_roles, track="fundamentals", weight=w("fundamentals")
        ),
        "event": _merge_reports(event_roles, track="event", weight=w("news")),
        "macro": _merge_reports(macro_roles, track="macro", weight=w("macro")),
    }
    # 归一化可用轨权重
    usable = {k: v for k, v in raw.items() if v.stance != "not_ready"}
    total = sum(v.weight for v in usable.values()) or 1.0
    for v in raw.values():
        if v.stance == "not_ready":
            v.weight = 0.0
        else:
            v.weight = round(v.weight / total, 3)
    return raw


def detect_conflicts(tracks: dict[str, TrackConclusion]) -> list[dict[str, str]]:
    """显式冲突：任意两轨正负对立。"""
    conflicts: list[dict[str, str]] = []
    items = [(k, t) for k, t in tracks.items() if t.stance in ("positive", "negative")]
    for i, (a, ta) in enumerate(items):
        for b, tb in items[i + 1 :]:
            if ta.stance != tb.stance:
                conflicts.append(
                    {
                        "a": a,
                        "b": b,
                        "detail": f"{a}={ta.stance} vs {b}={tb.stance}",
                    }
                )
    return conflicts


def soft_stance(
    tracks: dict[str, TrackConclusion],
    *,
    conflicts: list[dict[str, str]] | None = None,
) -> tuple[str, float]:
    """加权软立场；强冲突时标记 conflict（保留分数供展示）。"""
    score = 0.0
    conf = 0.0
    n = 0
    for t in tracks.values():
        if t.stance == "not_ready" or t.weight <= 0:
            continue
        sign = (
            1.0 if t.stance == "positive" else (-1.0 if t.stance == "negative" else 0.0)
        )
        score += sign * t.weight * max(t.confidence, 0.1)
        conf += t.confidence * t.weight
        n += 1
    if n == 0:
        return "not_ready", 0.0
    conflicts = conflicts if conflicts is not None else detect_conflicts(tracks)
    # 两对以上对立 → conflict
    if len(conflicts) >= 2:
        return "conflict", round(conf, 3)
    if score > 0.08:
        return "positive", round(conf, 3)
    if score < -0.08:
        return "negative", round(conf, 3)
    if conflicts:
        return "conflict", round(conf, 3)
    return "neutral", round(conf, 3)


def _dq_scale_mult(data_quality: dict[str, Any] | None) -> tuple[float, list[str]]:
    """证据缺口进缩放：非 ok 源按 playbook.dq_scale 乘子下调。"""
    dq = dict(data_quality or {})
    gaps: list[str] = []
    mult = 1.0
    try:
        from quant.agent.research_data import load_playbook

        table = dict(load_playbook().get("dq_scale") or {})
    except Exception:
        table = {
            "bars": 0.0,
            "fundamentals": 0.85,
            "news": 0.9,
            "macro": 0.92,
            "factors": 0.95,
        }
    for key, factor in table.items():
        row = dq.get(key) or {}
        st = str(row.get("status") or "")
        if st and st != "ok":
            gaps.append(f"{key}:{st}")
            try:
                mult *= float(factor)
            except (TypeError, ValueError):
                mult *= 0.9
    return max(0.0, min(1.0, mult)), gaps


def _scaled_stance(
    tracks: dict[str, TrackConclusion],
    data_quality: dict[str, Any] | None,
) -> tuple[str, float, list[dict[str, str]], float, list[str]]:
    conflicts = detect_conflicts(tracks)
    stance, confidence = soft_stance(tracks, conflicts=conflicts)
    dq_mult, dq_gaps = _dq_scale_mult(data_quality)
    if dq_mult < 1.0:
        confidence = round(float(confidence) * dq_mult, 3)
        # 证据空禁止硬偏多：降到 conflict/neutral 语义由仓位缩放体现
        if stance == "positive" and dq_mult < 0.85:
            stance = "conflict" if conflicts else "neutral"
    return stance, confidence, conflicts, dq_mult, dq_gaps


def _initial_envelope(
    tracks: dict[str, TrackConclusion],
    case: dict[str, Any],
    stance: str,
    dq_mult: float,
) -> dict[str, Any]:
    # 仓位信封：风险轨优先
    price = tracks.get("price")
    max_pos = 0.10
    if price and isinstance(price, TrackConclusion):
        if "reduce_position" in (price.signals or []) or price.stance == "negative":
            max_pos = 0.05
        elif price.stance == "positive":
            max_pos = 0.15
    if case.get("structure_role") == "follower":
        max_pos = min(max_pos, 0.08)
    if case.get("case_type") == "risk_off":
        max_pos = min(max_pos, 0.05)
    if stance in ("conflict", "not_ready", "negative"):
        max_pos = min(max_pos, 0.05)
    if dq_mult < 1.0:
        max_pos = round(max_pos * max(dq_mult, 0.3), 4)
    return {
        "max_position_pct": max_pos,
        "holding_horizon_days": int(case.get("holding_horizon_days") or 5),
        "kill_criteria": str(case.get("kill_criteria") or "关键假设被证伪"),
    }


def _fmt_num(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not (number == number):  # NaN
        return ""
    return f"{number:.{digits}f}"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not (number == number):
        return ""
    return f"{number * 100:.{digits}f}%"


def _track_snippet(track: TrackConclusion, limit: int = 72) -> str:
    text = str(track.summary or "").strip()
    if not text:
        return ""
    # 取判决首句，避免整段四段论挤进主管行
    for sep in ("。", "；", "|", "\n"):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
            break
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def stock_snapshot_from_tracks(
    tracks: dict[str, TrackConclusion],
) -> dict[str, Any]:
    """从分轨 evidence 抽出可展示的个股快照（现价/均线/估值等）。"""
    price = tracks.get("price")
    fund = tracks.get("fundamentals")
    pev = dict(price.evidence) if price and isinstance(price.evidence, dict) else {}
    fev = dict(fund.evidence) if fund and isinstance(fund.evidence, dict) else {}
    current = pev.get("current")
    ma20 = pev.get("ma20")
    ma5 = pev.get("ma5")
    dist_ma20 = None
    try:
        if current is not None and ma20 not in (None, 0, 0.0):
            dist_ma20 = float(current) / float(ma20) - 1.0
    except (TypeError, ValueError, ZeroDivisionError):
        dist_ma20 = None
    return {
        "current": current,
        "ma5": ma5,
        "ma20": ma20,
        "ret5": pev.get("ret5"),
        "ret20": pev.get("ret20"),
        "vol_ratio": pev.get("vol_ratio"),
        "range_position_20": pev.get("range_position_20", pev.get("pos20")),
        "range_position_60": pev.get("range_position_60", pev.get("pos60")),
        "verdict": pev.get("verdict"),
        "pe": fev.get("pe"),
        "pb": fev.get("pb"),
        "roe": fev.get("roe"),
        "growth": fev.get("growth"),
        "dist_ma20": None if dist_ma20 is None else round(dist_ma20, 4),
        "price_stance": getattr(price, "stance", None),
        "fund_stance": getattr(fund, "stance", None),
    }


def bind_kill_criteria(
    case: dict[str, Any],
    snapshot: dict[str, Any],
) -> str:
    """把模板失效条件绑定到个股数字（MA20/量比/现价）。"""
    template = str(case.get("kill_criteria") or "关键假设被证伪").strip()
    ma20 = snapshot.get("ma20")
    current = snapshot.get("current")
    vol = snapshot.get("vol_ratio")
    parts: list[str] = []
    ma20_txt = _fmt_num(ma20)
    cur_txt = _fmt_num(current)
    if ma20_txt:
        parts.append(f"收盘跌破MA20={ma20_txt}")
        if cur_txt:
            dist = snapshot.get("dist_ma20")
            dist_txt = _fmt_pct(dist) if dist is not None else ""
            if dist_txt:
                parts.append(f"现价{cur_txt}相对MA20 {dist_txt}")
    elif "均线" in template:
        parts.append(template)
    else:
        parts.append(template)
    vol_txt = _fmt_num(vol, 2)
    if vol_txt:
        parts.append(f"且量比≥1.5（当前={vol_txt}）")
    elif "放量" in template or ma20_txt:
        parts.append("且较近20日均量放量")
    # 去重保序
    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        if part and part not in seen:
            seen.add(part)
            ordered.append(part)
    return "；".join(ordered) if ordered else template


def _narrative(
    tracks: dict[str, TrackConclusion],
    case: dict[str, Any],
    stance: str,
    conflicts: list[dict[str, str]],
    snapshot: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    bull_bits: list[str] = []
    bear_bits: list[str] = []
    for key, track in tracks.items():
        snippet = _track_snippet(track)
        if track.stance == "positive":
            bull_bits.append(f"{key}偏多" + (f"（{snippet}）" if snippet else ""))
        elif track.stance == "negative":
            bear_bits.append(f"{key}偏空" + (f"（{snippet}）" if snippet else ""))
    bull_case = "；".join(bull_bits) if bull_bits else "无明显多头轨"
    bear_case = "；".join(bear_bits) if bear_bits else "无明显空头轨"
    snap = dict(snapshot or {})
    metrics: list[str] = []
    cur = _fmt_num(snap.get("current"))
    ma20 = _fmt_num(snap.get("ma20"))
    ret5 = _fmt_pct(snap.get("ret5"))
    pe = _fmt_num(snap.get("pe"), 1)
    if cur:
        metrics.append(f"现价{cur}")
    if ma20:
        metrics.append(f"MA20={ma20}")
    if ret5:
        metrics.append(f"5日{ret5}")
    if pe:
        metrics.append(f"PE={pe}")
    metric_txt = ("；" + "；".join(metrics)) if metrics else ""
    base_case = (
        f"身份={case.get('case_type', 'trend')}/"
        f"{case.get('structure_role', 'standalone')}；"
        f"软立场={stance}；冲突={len(conflicts)}组"
        f"{metric_txt}"
    )
    return bull_case, bear_case, base_case


def _final_verdict(
    *,
    symbol: str,
    stance: str,
    confidence: float,
    playbook: Any,
    snapshot: dict[str, Any],
    bull_case: str,
    bear_case: str,
    kill: str,
) -> dict[str, Any]:
    action = getattr(playbook, "action", "") or ""
    tradeable = bool(getattr(playbook, "tradeable", False))
    headline_map = {
        "positive": "偏多观察",
        "negative": "偏空防守",
        "conflict": "分轨冲突·先观望",
        "neutral": "中性观察",
        "not_ready": "证据不足",
    }
    action_zh = {
        "enter": "可试仓",
        "reduce": "降仓",
        "light": "轻仓",
        "watch": "观望不下单",
        "veto": "否决",
    }.get(str(action), str(action) or "观望")
    facts: list[str] = []
    cur = _fmt_num(snapshot.get("current"))
    ma20 = _fmt_num(snapshot.get("ma20"))
    dist = _fmt_pct(snapshot.get("dist_ma20"))
    ret5 = _fmt_pct(snapshot.get("ret5"))
    vol = _fmt_num(snapshot.get("vol_ratio"), 2)
    pe = _fmt_num(snapshot.get("pe"), 1)
    if cur:
        facts.append(f"现价 {cur}")
    if ma20:
        facts.append(f"MA20 {ma20}" + (f"（距均线 {dist}）" if dist else ""))
    if ret5:
        facts.append(f"近5日 {ret5}")
    if vol:
        facts.append(f"量比 {vol}")
    if pe:
        facts.append(f"PE {pe}")
    why = bull_case if stance == "positive" else (
        bear_case if stance == "negative" else f"多：{bull_case}｜空：{bear_case}"
    )
    return {
        "symbol": symbol,
        "headline": headline_map.get(stance, stance),
        "action_zh": action_zh,
        "tradeable": tradeable,
        "confidence": confidence,
        "facts": facts,
        "why": why,
        "kill": kill,
        "snapshot": snapshot,
    }


def _case_kill_rules(case: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        from quant.agent.research_data import load_case_identity

        return list(
            (load_case_identity().get("kill_rules") or {}).get(
                str(case.get("case_type") or ""),
                [],
            )
            or []
        )
    except Exception:
        return []


def _build_hypothesis(
    *,
    case: dict[str, Any],
    theme: str,
    stance: str,
    playbook: Any,
    base_case: str,
    dq_gaps: list[str],
    snapshot: dict[str, Any] | None = None,
    kill: str | None = None,
) -> dict[str, Any]:
    metric = "next_open_premium"
    if case.get("case_type") == "theme_beta":
        metric = "next_open_premium"
    kill_txt = str(kill or playbook.kill_criteria or "")
    # 失效可执行化：自然语言 + 结构化规则并存
    return {
        "thesis": base_case + f"；策略动作={playbook.action}",
        "metric": metric,
        "horizon_days": playbook.holding_horizon_days,
        "kill": kill_txt,
        "kill_rules": _case_kill_rules(case),
        "track": f"research_{case.get('case_type') or 'trend'}",
        "theme_label": theme,
        "case_type": case.get("case_type"),
        "structure_role": case.get("structure_role"),
        "soft_stance": stance,
        "universe": playbook.universe,
        "action": playbook.action,
        "tradeable": playbook.tradeable,
        "dq_gaps": dq_gaps,
        "snapshot": dict(snapshot or {}),
    }


def manager_synthesis(
    tracks: dict[str, TrackConclusion],
    *,
    case: dict[str, Any] | None = None,
    theme_ctx: dict[str, Any] | None = None,
    symbol: str = "",
    debate_rounds: int = 0,
    data_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """研究主管：标冲突、仓位信封、假说草案 + 策略剧本。"""
    from quant.agent.strategy_playbook import build_strategy_playbook

    case = dict(case or {})
    theme_ctx = dict(theme_ctx or {})
    stance, confidence, conflicts, dq_mult, dq_gaps = _scaled_stance(
        tracks, data_quality,
    )
    snapshot = stock_snapshot_from_tracks(tracks)
    bound_kill = bind_kill_criteria(case, snapshot)
    case["kill_criteria"] = bound_kill

    envelope = _initial_envelope(tracks, case, stance, dq_mult)
    envelope["kill_criteria"] = bound_kill
    theme = str(case.get("theme_label") or theme_ctx.get("theme_name") or "")
    symbol_hint = theme or case.get("case_type") or "research"
    primary = symbol or str(case.get("symbol") or "")

    bull_case, bear_case, base_case = _narrative(
        tracks, case, stance, conflicts, snapshot,
    )

    playbook = build_strategy_playbook(
        primary or "000000",
        soft_stance=stance,
        case=case,
        theme_ctx=theme_ctx,
        position_envelope=dict(envelope),
    )
    # 仓位信封与剧本对齐（资格 / 执行 / 研究缩放）
    envelope["max_position_pct"] = playbook.max_position_pct
    envelope["holding_horizon_days"] = playbook.holding_horizon_days
    envelope["kill_criteria"] = playbook.kill_criteria or bound_kill
    envelope["tradeable"] = playbook.tradeable
    envelope["action"] = playbook.action
    envelope["size_mult"] = playbook.size_mult
    envelope["eligibility"] = playbook.eligibility
    envelope["execution"] = playbook.execution
    envelope["research_scale"] = playbook.research_scale
    envelope["one_day_tour"] = playbook.one_day_tour
    envelope["dq_scale_mult"] = dq_mult
    envelope["dq_gaps"] = dq_gaps

    kill_final = str(playbook.kill_criteria or bound_kill)
    hypothesis = _build_hypothesis(
        case=case,
        theme=theme,
        stance=stance,
        playbook=playbook,
        base_case=base_case,
        dq_gaps=dq_gaps,
        snapshot=snapshot,
        kill=kill_final,
    )
    final_verdict = _final_verdict(
        symbol=primary,
        stance=stance,
        confidence=confidence,
        playbook=playbook,
        snapshot=snapshot,
        bull_case=bull_case,
        bear_case=bear_case,
        kill=kill_final,
    )

    return {
        "recommendation": stance,
        "confidence": confidence,
        "conflicts": conflicts,
        "dq_scale_mult": dq_mult,
        "dq_gaps": dq_gaps,
        "tracks": {k: v.to_dict() for k, v in tracks.items()},
        "bull_case": bull_case,
        "bear_case": bear_case,
        "base_case": base_case,
        "stock_snapshot": snapshot,
        "final_verdict": final_verdict,
        "position_envelope": envelope,
        "strategy_playbook": playbook.to_dict(),
        "hypothesis": hypothesis,
        "debate_rounds_completed": debate_rounds,
        "analyst_count": sum(len(t.roles) for t in tracks.values()),
        "symbol_hint": symbol_hint,
        "bull_signals": sum(1 for t in tracks.values() if t.stance == "positive"),
        "bear_signals": sum(1 for t in tracks.values() if t.stance == "negative"),
        "risk_count": sum(len(t.risks) for t in tracks.values()),
    }


__all__ = [
    "TRACK_KEYS",
    "TrackConclusion",
    "bind_kill_criteria",
    "build_tracks",
    "detect_conflicts",
    "manager_synthesis",
    "soft_stance",
    "stock_snapshot_from_tracks",
]
