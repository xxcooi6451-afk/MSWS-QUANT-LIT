"""题材延续裁决：轮动标签 × 资金结构 → 一日游 / 试探 / 延续 / 主线发酵 / 假回流。

规则可测、无 LLM。阈值偏保守：宁可标「试探」，也不轻易标「延续优先」。

裁决优先级（功能语义锁死，不可改序）：
  假回流/退潮 → 一日游 → 主线发酵 → 延续优先 → 试探

实盘用法：
  - 裁决是「仓位态度」，不是买卖点；一日游/假回流默认不进可交易主链。
  - 单日资金快照用 derive_radar_fund_features 映射到 Cons/Struct/FMom/Align。
  - 天梯高度/封板只作辅证文案，不改变裁决门槛（保持可测口径稳定）。
"""

from __future__ import annotations

from typing import Any

# 裁决常量（API / UI 共用）
VERDICT_DAY_TRIP = "一日游"
VERDICT_PROBE = "试探"
VERDICT_CONTINUE = "延续优先"
VERDICT_MAINLINE = "主线发酵"
VERDICT_FALSE_RETURN = "假回流/退潮"

VERDICT_LABELS = (
    VERDICT_DAY_TRIP,
    VERDICT_PROBE,
    VERDICT_CONTINUE,
    VERDICT_MAINLINE,
    VERDICT_FALSE_RETURN,
)

# 软裁剪：一日游封顶、主线发酵保底
_SCORE_CAP_DAY_TRIP = 35.0
_SCORE_FLOOR_MAINLINE = 65.0
_SCORE_CAP_FALSE = 40.0

# 阈值（单测锁死）
_CONS_WEAK = 0.45
_CONS_OK = 0.55
_STRUCT_WEAK = 0.40
_STRUCT_OK = 0.50
_ALIGN_OK = 0.45
_STREAK_NORM = 5.0  # streak / 5 → [0,1]


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _last_n_nets(nets: list[Any], n: int = 2) -> list[float]:
    out: list[float] = []
    for v in reversed(list(nets or [])):
        if v is None:
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
        if len(out) >= n:
            break
    out.reverse()
    return out


def _struct_bearish(
    fund_struct: float, large_force: float | None, net: float | None
) -> bool:
    if fund_struct < _STRUCT_WEAK:
        return True
    # 净流入为正但主力为负 → 结构背离
    return net is not None and large_force is not None and net > 0 and large_force < 0


def _radar_struct(yi: float, net: float, large_force: float | None) -> float:
    lf = large_force
    if lf is None:
        struct = 0.50 if yi >= 0 else 0.35
    elif yi > 0 and lf > 0:
        # 主力同向：按主力占净流入比例抬结构分
        ratio = min(1.5, lf / max(net, 1.0))
        struct = _clip01(0.55 + 0.25 * min(1.0, ratio))
    elif yi > 0 and lf < 0:
        struct = 0.28  # 经典背离：散户抬、主力撤
    elif yi < 0 and lf < 0:
        struct = 0.32
    else:
        struct = 0.42
    return struct


def _radar_price_features(pct: float | None, yi: float) -> tuple[float, float]:
    p = _f(pct, 0.0)
    # FMom：用板块涨幅作弱动量；无涨幅则中性
    if pct is None:
        fmom = 0.50
    elif p >= 0:
        fmom = _clip01(0.50 + min(0.35, p / 8.0))
    else:
        fmom = _clip01(0.50 - min(0.30, abs(p) / 8.0))

    if pct is None:
        align = 0.55 if yi > 0 else 0.30
    elif (yi > 0 and p > 0) or (yi < 0 and p < 0):
        align = _clip01(0.55 + min(0.30, abs(p) / 10.0))
    elif yi > 0 and p <= 0:
        align = 0.32  # 资金进、价格不跟
    else:
        align = 0.28
    return fmom, align


def derive_radar_fund_features(
    *,
    net_inflow: float | None = None,
    large_force: float | None = None,
    super_inflow: float | None = None,
    big_inflow: float | None = None,
    pct: float | None = None,
) -> dict[str, Any]:
    """单日板块资金快照 → 与多日 hist 同尺度的 Cons/Struct/FMom/Align。"""
    net = None if net_inflow is None else _f(net_inflow)
    lf = large_force
    if lf is None and (super_inflow is not None or big_inflow is not None):
        lf = _f(super_inflow) + _f(big_inflow)
    elif lf is not None:
        lf = _f(lf)

    if net is None:
        return {
            "fund_available": False,
            "fund_cons": 0.5,
            "fund_struct": 0.5,
            "fund_fmom": 0.5,
            "fund_align": 0.5,
            "fund_pos_streak": 0,
            "fund_score": None,
            "net_inflow_hist": [],
            "large_force_hist": [],
            "large_force": None,
        }

    yi = net / 1e8
    # Cons：流入越强越高；流出快速掉到弱档
    if yi >= 0:
        cons = _clip01(0.55 + min(0.40, yi / 8.0))
    else:
        cons = _clip01(0.40 - min(0.30, abs(yi) / 8.0))
    struct = _radar_struct(yi, net, lf)
    fmom, align = _radar_price_features(pct, yi)

    pos_streak = 1 if yi > 0 else 0
    fund_score = round(55.0 + 35.0 * (cons - 0.5) + 10.0 * (struct - 0.5), 1)
    fund_score = max(15.0, min(90.0, fund_score))

    return {
        "fund_available": True,
        "fund_cons": round(cons, 3),
        "fund_struct": round(struct, 3),
        "fund_fmom": round(fmom, 3),
        "fund_align": round(align, 3),
        "fund_pos_streak": pos_streak,
        "fund_score": fund_score,
        "net_inflow_hist": [net],
        "large_force_hist": [lf] if lf is not None else [],
        "large_force": lf,
    }


def compute_continuation_score(
    *,
    streak: int = 0,
    fund_cons: float = 0.5,
    fund_struct: float = 0.5,
    fund_fmom: float = 0.5,
    fund_align: float = 0.5,
    ladder_n: float = 0.0,
) -> float:
    """0–100 展示分（未按 verdict 裁剪）。

    ladder_n ∈ [0,1] 为天梯辅证强度（可选，默认 0，不影响旧调用）。
    """
    streak_n = _clip01(_i(streak) / _STREAK_NORM)
    lad = _clip01(_f(ladder_n, 0.0))
    if lad > 0:
        # 有天梯辅证时只占 5%，从 streak/fund 边际挪出。
        raw = 100.0 * (
            0.32 * streak_n
            + 0.24 * _clip01(_f(fund_cons, 0.5))
            + 0.19 * _clip01(_f(fund_struct, 0.5))
            + 0.10 * _clip01(_f(fund_fmom, 0.5))
            + 0.10 * _clip01(_f(fund_align, 0.5))
            + 0.05 * lad
        )
    else:
        raw = 100.0 * (
            0.35 * streak_n
            + 0.25 * _clip01(_f(fund_cons, 0.5))
            + 0.20 * _clip01(_f(fund_struct, 0.5))
            + 0.10 * _clip01(_f(fund_fmom, 0.5))
            + 0.10 * _clip01(_f(fund_align, 0.5))
        )
    return round(raw, 1)


def ladder_confirm_strength(
    *,
    height: int = 0,
    seal: int = 0,
    total_height: int = 0,
    promote_rate: float = 0.0,
) -> float:
    """天梯辅证强度 0–1：龙头高度 + 封板密度 + 晋级率。不改裁决门槛。"""
    h = max(0, _i(height))
    s = max(0, _i(seal))
    th = max(0, _i(total_height))
    pr = max(0.0, _f(promote_rate))
    peak = _clip01(h / 4.0)  # 4 板封顶
    dens = _clip01(s / 12.0)
    depth = _clip01(th / 24.0)
    promo = _clip01(pr / 60.0)
    return round(_clip01(0.40 * peak + 0.30 * dens + 0.15 * depth + 0.15 * promo), 3)


def _apply_verdict_score_cap(score: float, verdict: str) -> float:
    s = float(score)
    if verdict == VERDICT_DAY_TRIP:
        s = min(s, _SCORE_CAP_DAY_TRIP)
    elif verdict == VERDICT_MAINLINE:
        s = max(s, _SCORE_FLOOR_MAINLINE)
    elif verdict == VERDICT_FALSE_RETURN:
        s = min(s, _SCORE_CAP_FALSE)
    return round(s, 1)


def _latest_large_force(values: list[float | None]) -> float | None:
    for value in reversed(values):
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _false_return_reason(
    *, tag, life, streak, fund_cons, fund_struct, recent, last_lf, last_net
) -> str:
    recent_outflow = bool(recent) and all(value < 0 for value in recent)
    life_fade = life in ("fade", "diverge", "退潮", "分歧")
    if tag == "回流" and (
        recent_outflow or _struct_bearish(fund_struct, last_lf, last_net)
    ):
        return "回流但近端资金转负或主力背离"
    if life_fade and (recent_outflow or fund_cons < _CONS_WEAK):
        return "生命周期退潮/分歧且资金转弱"
    if tag == "退潮" and streak == 0:
        return "已退潮离榜"
    return ""


def _day_trip_reason(
    *, tag, streak, fund_pos_streak, fund_cons, fund_struct, last_lf, last_net
) -> str:
    if not (
        streak <= 1
        and tag == "新晋"
        and (
            fund_pos_streak <= 1
            or fund_cons < _CONS_WEAK
            or _struct_bearish(fund_struct, last_lf, last_net)
            or (last_net is not None and last_net > 0 and fund_struct < _STRUCT_WEAK)
        )
    ):
        return ""
    bits = []
    if fund_pos_streak <= 1:
        bits.append("正流入连续≤1")
    if fund_cons < _CONS_WEAK:
        bits.append("Cons弱")
    if _struct_bearish(fund_struct, last_lf, last_net):
        bits.append("结构背离")
    return "新晋短脉冲：" + "、".join(bits or ["资金未确认"])


def _mainline_reason(
    *, tag, life, streak, rank, top_n, fund_cons, fund_struct, fund_align
) -> str:
    if (
        life in ("ferment", "发酵")
        and (streak >= 2 or tag == "连续")
        and fund_cons >= _CONS_OK
        and fund_struct >= _STRUCT_OK
        and fund_align >= _ALIGN_OK
        and (rank is None or int(rank) <= max(3, int(top_n)))
    ):
        return "发酵+连续且资金 Cons/Struct/Align 共振"
    return ""


def _continue_reason(*, tag, streak, fund_cons, fund_struct, fund_align) -> str:
    if (
        (streak >= 2 or tag == "连续")
        and fund_cons >= _CONS_OK
        and fund_struct >= _STRUCT_OK
        and fund_align >= _ALIGN_OK
    ):
        return "连续上榜且资金同向确认"
    return ""


def _probe_reason(*, tag, streak, fund_cons) -> str:
    if streak >= 2 and fund_cons < _CONS_OK:
        return "连板/连上榜但资金持续性一般"
    if tag == "新晋" and fund_cons >= _CONS_OK:
        return "新晋但资金尚可，观察明日"
    if tag == "回流":
        return "回流待资金再确认"
    return "轮动与资金未强共振，仓位克制"


def _decide_continuation(**context) -> tuple[str, list[str]]:
    reason = _false_return_reason(
        tag=context["tag"],
        life=context["life"],
        streak=context["streak"],
        fund_cons=context["fund_cons"],
        fund_struct=context["fund_struct"],
        recent=context["recent"],
        last_lf=context["last_lf"],
        last_net=context["last_net"],
    )
    if reason:
        return VERDICT_FALSE_RETURN, [reason]
    reason = _day_trip_reason(
        tag=context["tag"],
        streak=context["streak"],
        fund_pos_streak=context["fund_pos_streak"],
        fund_cons=context["fund_cons"],
        fund_struct=context["fund_struct"],
        last_lf=context["last_lf"],
        last_net=context["last_net"],
    )
    if reason:
        return VERDICT_DAY_TRIP, [reason]
    reason = _mainline_reason(
        tag=context["tag"],
        life=context["life"],
        streak=context["streak"],
        rank=context["rank"],
        top_n=context["top_n"],
        fund_cons=context["fund_cons"],
        fund_struct=context["fund_struct"],
        fund_align=context["fund_align"],
    )
    if reason:
        return VERDICT_MAINLINE, [reason]
    reason = _continue_reason(
        tag=context["tag"],
        streak=context["streak"],
        fund_cons=context["fund_cons"],
        fund_struct=context["fund_struct"],
        fund_align=context["fund_align"],
    )
    if reason:
        return VERDICT_CONTINUE, [reason]
    return VERDICT_PROBE, [
        _probe_reason(
            tag=context["tag"],
            streak=context["streak"],
            fund_cons=context["fund_cons"],
        )
    ]


def _continuation_score_payload(
    *,
    streak,
    fund_cons,
    fund_struct,
    fund_fmom,
    fund_align,
    fund_available,
    ladder_n,
    verdict,
) -> dict[str, Any]:
    raw_score = compute_continuation_score(
        streak=streak,
        fund_cons=fund_cons,
        fund_struct=fund_struct,
        fund_fmom=fund_fmom,
        fund_align=fund_align,
        ladder_n=ladder_n,
    )
    if not fund_available:
        raw_score = round(min(raw_score, 50.0) * 0.85 + 7.5, 1)
    score = _apply_verdict_score_cap(raw_score, verdict)
    formula = (
        "0.32·streak_n+0.24Cons+0.19Struct+0.10FMom+0.10Align+0.05Ladder"
        if ladder_n > 0
        else "0.35·streak_n+0.25Cons+0.20Struct+0.10FMom+0.10Align"
    )
    return {
        "continuation_score": score,
        "continuation_ladder_n": ladder_n,
        "continuation_formula": (
            formula
            + f"（一日游≤{_SCORE_CAP_DAY_TRIP:.0f}"
            f"/主线≥{_SCORE_FLOOR_MAINLINE:.0f}）"
        ),
    }


def _continuation_context(
    *,
    tag,
    lifecycle,
    streak,
    rank,
    top_n,
    fund_cons,
    fund_struct,
    fund_fmom,
    fund_align,
    fund_pos_streak,
    net_inflow_hist,
    large_force_hist,
) -> dict[str, Any]:
    recent = _last_n_nets(list(net_inflow_hist or []), 2)
    return {
        "tag": str(tag or "").strip(),
        "life": str(lifecycle or "").strip().lower(),
        "streak": max(0, _i(streak)),
        "rank": rank,
        "top_n": top_n,
        "fund_cons": _f(fund_cons, 0.5),
        "fund_struct": _f(fund_struct, 0.5),
        "fund_fmom": _f(fund_fmom, 0.5),
        "fund_align": _f(fund_align, 0.5),
        "fund_pos_streak": max(0, _i(fund_pos_streak)),
        "recent": recent,
        "last_net": recent[-1] if recent else None,
        "last_lf": _latest_large_force(list(large_force_hist or [])),
    }


def label_continuation_verdict(
    *,
    tag: str = "",
    streak: int = 0,
    max_streak: int = 0,
    lifecycle: str = "",
    rank: int | None = None,
    top_n: int = 30,
    fund_cons: float = 0.5,
    fund_struct: float = 0.5,
    fund_fmom: float = 0.5,
    fund_align: float = 0.5,
    fund_pos_streak: int = 0,
    fund_available: bool = False,
    net_inflow_hist: list[float | None] | None = None,
    large_force_hist: list[float | None] | None = None,
    fund_score: float | None = None,
    height: int = 0,
    seal: int = 0,
    total_height: int = 0,
    promote_rate: float = 0.0,
) -> dict[str, Any]:
    """轮动 + 资金 → 延续裁决。

    优先级：假回流/退潮 → 一日游 → 主线发酵 → 延续优先 → 试探。
    """
    _ = fund_score, max_streak  # 公开兼容参数，不参与裁决。
    context = _continuation_context(
        tag=tag,
        lifecycle=lifecycle,
        streak=streak,
        rank=rank,
        top_n=top_n,
        fund_cons=fund_cons,
        fund_struct=fund_struct,
        fund_fmom=fund_fmom,
        fund_align=fund_align,
        fund_pos_streak=fund_pos_streak,
        net_inflow_hist=net_inflow_hist,
        large_force_hist=large_force_hist,
    )
    ladder_n = ladder_confirm_strength(
        height=height,
        seal=seal,
        total_height=total_height,
        promote_rate=promote_rate,
    )
    verdict, reasons = _decide_continuation(**context)

    # 无资金时：不标主线/延续，最多试探或一日游（若新晋）
    if not fund_available and verdict in (VERDICT_MAINLINE, VERDICT_CONTINUE):
        verdict = VERDICT_PROBE
        reasons.append("缺资金序列，降级为试探")

    # 天梯辅证：只写原因，不改裁决门槛
    if ladder_n >= 0.55 and verdict in (VERDICT_CONTINUE, VERDICT_MAINLINE):
        reasons.append(
            f"天梯梯队确认(高{ _i(height) }/封{_i(seal)}/厚{_i(total_height)})"
        )
    elif ladder_n >= 0.55 and verdict == VERDICT_PROBE:
        reasons.append("天梯厚度尚可，资金或轮动未齐，继续观察")
    elif ladder_n < 0.25 and verdict in (VERDICT_CONTINUE, VERDICT_MAINLINE):
        reasons.append("资金轮动达标但天梯偏薄，注意兑现")

    score_payload = _continuation_score_payload(
        streak=context["streak"],
        fund_cons=context["fund_cons"],
        fund_struct=context["fund_struct"],
        fund_fmom=context["fund_fmom"],
        fund_align=context["fund_align"],
        fund_available=fund_available,
        ladder_n=ladder_n,
        verdict=verdict,
    )
    return {
        "continuation_verdict": verdict,
        "continuation_reason": "；".join(reasons) if reasons else verdict,
        **score_payload,
    }


def apply_continuation_verdict(
    theme: dict[str, Any], *, top_n: int = 30
) -> dict[str, Any]:
    """就地/拷贝写入延续裁决字段。"""
    nets = list(theme.get("net_inflow_hist") or [])
    fund_available = bool(theme.get("fund_available")) or any(
        v is not None for v in nets
    )
    # fund_score 非空也视为有资金观测
    if theme.get("fund_score") is not None:
        fund_available = True
    metrics = label_continuation_verdict(
        tag=str(theme.get("tag") or theme.get("rotation_tag") or ""),
        streak=_i(theme.get("streak")),
        max_streak=_i(theme.get("max_streak")),
        lifecycle=str(theme.get("lifecycle") or ""),
        rank=theme.get("rank")
        if theme.get("rank") is not None
        else theme.get("asof_rank"),
        top_n=top_n,
        fund_cons=_f(theme.get("fund_cons"), 0.5),
        fund_struct=_f(theme.get("fund_struct"), 0.5),
        fund_fmom=_f(theme.get("fund_fmom"), 0.5),
        fund_align=_f(theme.get("fund_align"), 0.5),
        fund_pos_streak=_i(theme.get("fund_pos_streak")),
        fund_available=fund_available,
        net_inflow_hist=nets,
        large_force_hist=list(theme.get("large_force_hist") or []),
        fund_score=theme.get("fund_score"),
        height=_i(theme.get("height") or theme.get("lbts")),
        seal=_i(theme.get("seal")),
        total_height=_i(theme.get("total_height")),
        promote_rate=_f(theme.get("promote_rate")),
    )
    out = dict(theme)
    out.update(metrics)
    return out
