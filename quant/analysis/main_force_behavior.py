"""多周期主力行为识别（价量 + 资金/换手/语境推断，非真实意图）。

基于本地 StockDB 日/分钟 OHLCV，并交叉：
- 资金分单（``资金流``）
- 换手/成交额代理（日K附加字段）
- 涨停/天梯语境（档案注入）

输出加仓/洗盘/抢筹/拉升/出货/观望；intent_flag=NOT_REAL_INTENT。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

VERSION = "main_force_behavior_v1.9"
INTENT_FLAG = "NOT_REAL_INTENT"
RULE_VERSION = "v22_structure_s0"

# 流通市值分档阈值（元）：小/中/大 → 换手高潮判定自适应
_FLOAT_MV_SMALL = 5.0e9      # < 50 亿
_FLOAT_MV_LARGE = 2.0e10     # ≥ 200 亿
_CLIMAX_BY_BUCKET = {
    "small": {"turnover_z": 2.0, "amt_z": 2.0, "turnover_abs": 12.0},
    "mid": {"turnover_z": 2.5, "amt_z": 2.5, "turnover_abs": 15.0},
    "large": {"turnover_z": 3.0, "amt_z": 3.0, "turnover_abs": 8.0},
}

BEHAVIORS = ("加仓", "洗盘", "抢筹", "拉升", "出货", "观望")

# 合成权重：日线定阶段，分钟确认节奏
TF_WEIGHTS: dict[str, float] = {
    "1d": 0.35,
    "60m": 0.25,
    "30m": 0.15,
    "15m": 0.15,
    "5m": 0.10,
}

TF_WINDOWS: dict[str, int] = {
    "1d": 20,
    "60m": 24,
    "30m": 32,
    "15m": 40,
    "5m": 48,
}

# 各周期「显著涨跌」阈值（窗口累计）
TF_RET_STRONG: dict[str, float] = {
    "1d": 0.06,
    "60m": 0.035,
    "30m": 0.03,
    "15m": 0.025,
    "5m": 0.02,
}


@dataclass(frozen=True)
class _Features:
    ret: float
    close_loc: float
    vol_ratio: float
    up_vol_share: float
    shadow_bias: float
    hh_hl: bool
    reclaim: float
    max_dd: float
    climax_vol: bool
    vol_at_low_ratio: float
    advance_vol: float
    pullback_vol: float
    n: int


def _f(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    else:
        return x if x == x else default  # NaN guard


def _sma(xs: list[float], n: int) -> float:
    if not xs:
        return 0.0
    w = xs[-n:] if n > 0 else xs
    return sum(w) / len(w) if w else 0.0


def _extract_features(bars: list[dict[str, Any]], window: int) -> _Features | None:
    if len(bars) < max(5, window // 3):
        return None
    w = bars[-window:] if len(bars) >= window else bars
    n = len(w)
    opens = [_f(b.get("open")) for b in w]
    highs = [_f(b.get("high")) for b in w]
    lows = [_f(b.get("low")) for b in w]
    closes = [_f(b.get("close")) for b in w]
    vols = [_f(b.get("volume")) for b in w]

    c0, c1 = closes[0], closes[-1]
    ret = (c1 / c0 - 1.0) if c0 > 0 else 0.0

    locs: list[float] = []
    upper: list[float] = []
    lower: list[float] = []
    for o, h, low, c in zip(opens, highs, lows, closes, strict=False):
        rng = h - low
        if rng <= 1e-12:
            locs.append(0.5)
            upper.append(0.0)
            lower.append(0.0)
        else:
            locs.append((c - low) / rng)
            upper.append((h - max(o, c)) / rng)
            lower.append((min(o, c) - low) / rng)
    close_loc = sum(locs[-min(5, n) :]) / min(5, n)
    shadow_bias = _sma(lower, 5) - _sma(upper, 5)

    avg_vol = _sma(vols, n) or 1.0
    recent_vol = _sma(vols, min(5, n))
    vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0
    climax_vol = any(v >= 2.0 * avg_vol for v in vols)

    up_vol = sum(v for o, c, v in zip(opens, closes, vols, strict=False) if c >= o)
    down_vol = sum(v for o, c, v in zip(opens, closes, vols, strict=False) if c < o)
    tot = up_vol + down_vol
    up_vol_share = up_vol / tot if tot > 0 else 0.5

    # 结构：后半段是否更高高+更高低
    mid = n // 2
    hh_hl = (
        max(highs[mid:]) > max(highs[:mid])
        and min(lows[mid:]) > min(lows[: mid or 1])
    )

    # 急跌回收：找窗口内最低点，看其后收回幅度
    low_i = min(range(n), key=lambda i: lows[i])
    peak_before = max(highs[: low_i + 1]) if low_i >= 0 else highs[0]
    drop = peak_before - lows[low_i]
    reclaim = 0.0
    max_dd = 0.0
    peak = closes[0]
    for c in closes:
        peak = max(peak, c)
        if peak > 0:
            max_dd = max(max_dd, (peak - c) / peak)
    if drop > 1e-12 and low_i < n - 1:
        reclaim = (closes[-1] - lows[low_i]) / drop
    # 低点附近（含前后各1根）量能相对均量
    lo0 = max(0, low_i - 1)
    lo1 = min(n, low_i + 2)
    vol_at_low = max(vols[lo0:lo1]) if lo1 > lo0 else vols[low_i]
    vol_at_low_ratio = vol_at_low / avg_vol if avg_vol > 0 else 1.0

    # 推进 vs 回撤量能
    adv, pul, ac, pc = 0.0, 0.0, 0, 0
    for i in range(1, n):
        if closes[i] >= closes[i - 1]:
            adv += vols[i]
            ac += 1
        else:
            pul += vols[i]
            pc += 1
    advance_vol = adv / ac if ac else 0.0
    pullback_vol = pul / pc if pc else 0.0

    return _Features(
        ret=ret,
        close_loc=close_loc,
        vol_ratio=vol_ratio,
        up_vol_share=up_vol_share,
        shadow_bias=shadow_bias,
        hh_hl=hh_hl,
        reclaim=reclaim,
        max_dd=max_dd,
        climax_vol=climax_vol,
        vol_at_low_ratio=vol_at_low_ratio,
        advance_vol=advance_vol,
        pullback_vol=pullback_vol,
        n=n,
    )


def _score_behaviors(tf: str, feat: _Features) -> dict[str, float]:
    strong = TF_RET_STRONG.get(tf, 0.03)
    mild = strong * 0.45
    s = dict.fromkeys(("加仓", "洗盘", "抢筹", "拉升", "出货"), 0.0)

    # —— 加仓 ——
    if abs(feat.ret) <= mild * 1.2 and feat.up_vol_share >= 0.55:
        s["加仓"] += 35
    if feat.ret < 0 and feat.ret > -strong and feat.shadow_bias > 0.05:
        s["加仓"] += 25
    if feat.up_vol_share >= 0.58 and feat.close_loc >= 0.55 and abs(feat.ret) < strong:
        s["加仓"] += 20
    if feat.ret > strong * 1.2 and feat.climax_vol:
        s["加仓"] -= 25  # 高潮大涨更像抢筹/出货前兆，削弱吸筹

    # —— 洗盘 ——
    if feat.max_dd >= mild and feat.reclaim >= 0.45:
        s["洗盘"] += 40
    if feat.reclaim >= 0.55 and feat.vol_at_low_ratio >= 1.5:
        s["洗盘"] += 30
    if feat.reclaim >= 0.65 and feat.vol_ratio >= 1.1:
        s["洗盘"] += 20
    if feat.shadow_bias > 0.08 and feat.max_dd >= mild * 0.8:
        s["洗盘"] += 15
    if feat.vol_at_low_ratio >= 2.0 and feat.reclaim >= 0.4:
        s["洗盘"] += 15

    # —— 抢筹 ——
    if feat.ret >= strong * 0.8 and feat.vol_ratio >= 1.35 and feat.close_loc >= 0.7:
        s["抢筹"] += 45
    if feat.ret >= mild and feat.up_vol_share >= 0.65 and feat.vol_ratio >= 1.2:
        s["抢筹"] += 25
    if feat.close_loc >= 0.75 and feat.climax_vol and feat.ret > 0:
        s["抢筹"] += 15
    if feat.ret >= strong and feat.up_vol_share >= 0.8 and feat.close_loc >= 0.7:
        s["抢筹"] += 20

    # —— 拉升 ——
    if feat.hh_hl and feat.ret >= mild * 0.6:
        s["拉升"] += 40
    if (
        feat.ret > 0
        and feat.advance_vol > 0
        and feat.pullback_vol > 0
        and feat.advance_vol >= feat.pullback_vol * 1.15
    ):
        s["拉升"] += 25
    if feat.hh_hl and 0.8 <= feat.vol_ratio <= 1.8 and not feat.climax_vol:
        s["拉升"] += 15
    if feat.close_loc < 0.4 and feat.ret > mild:
        s["拉升"] -= 20

    # —— 出货 ——
    if feat.ret >= mild * 0.5 and feat.up_vol_share <= 0.45:
        s["出货"] += 35
    if feat.close_loc <= 0.4 and feat.vol_ratio >= 1.3 and feat.ret > -mild:
        s["出货"] += 30
    if feat.max_dd < mild * 0.5 and feat.ret > -mild and feat.up_vol_share < 0.48 and feat.vol_ratio >= 1.2:
        s["出货"] += 15
    if feat.ret < -strong and feat.vol_ratio >= 1.5 and feat.close_loc <= 0.35:
        s["出货"] += 20  # 放量砸盘亦计入派发侧

    # clamp
    for k in s:
        s[k] = max(0.0, min(100.0, s[k]))
    return s


def _pick_behavior(scores: dict[str, float]) -> tuple[str, float, list[dict[str, Any]]]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    evidence = [
        {"field": "score_" + k, "value": round(v, 1)}
        for k, v in ranked
        if v > 0
    ]
    if top_score < 28 or (top_score - second) < 12:
        return "观望", top_score, evidence
    return top_name, top_score, evidence


def _feat_evidence(feat: _Features) -> list[dict[str, Any]]:
    return [
        {"field": "ret", "value": round(feat.ret * 100, 2), "unit": "%"},
        {"field": "close_loc", "value": round(feat.close_loc, 3)},
        {"field": "vol_ratio", "value": round(feat.vol_ratio, 3)},
        {"field": "up_vol_share", "value": round(feat.up_vol_share, 3)},
        {"field": "shadow_bias", "value": round(feat.shadow_bias, 3)},
        {"field": "hh_hl", "value": feat.hh_hl},
        {"field": "reclaim", "value": round(feat.reclaim, 3)},
        {"field": "max_dd", "value": round(feat.max_dd * 100, 2), "unit": "%"},
        {"field": "vol_at_low_ratio", "value": round(feat.vol_at_low_ratio, 3)},
        {"field": "bars", "value": feat.n},
    ]


def analyze_timeframe(
    bars: list[dict[str, Any]],
    *,
    tf: str,
) -> dict[str, Any]:
    """单周期行为分析。"""
    window = TF_WINDOWS.get(tf, 20)
    if not bars:
        return {
            "behavior": "观望",
            "status": "empty",
            "score": {},
            "evidence": [],
            "asof": "",
            "tf": tf,
        }
    feat = _extract_features(bars, window)
    if feat is None:
        return {
            "behavior": "观望",
            "status": "insufficient",
            "score": {},
            "evidence": [],
            "asof": str(bars[-1].get("datetime") or bars[-1].get("date") or ""),
            "tf": tf,
        }
    scores = _score_behaviors(tf, feat)
    behavior, top, score_ev = _pick_behavior(scores)
    asof = str(bars[-1].get("datetime") or bars[-1].get("date") or "")
    return {
        "behavior": behavior,
        "status": "ok",
        "top_score": round(top, 1),
        "score": {k: round(v, 1) for k, v in scores.items()},
        "evidence": _feat_evidence(feat) + score_ev,
        "asof": asof,
        "tf": tf,
        "intent_flag": INTENT_FLAG,
    }


def _confidence(agree_n: int, conflict: bool, top_weight: float) -> str:
    if conflict:
        return "低"
    if agree_n >= 3 and top_weight >= 0.5:
        return "高"
    if agree_n >= 2 or top_weight >= 0.35:
        return "中"
    return "低"


def _summary_text(
    primary: str,
    conf: str,
    tfs: dict[str, dict[str, Any]],
    conflict_note: str,
) -> str:
    parts = [f"多周期综合偏向「{primary}」（置信度{conf}）"]
    brief = []
    for tf in ("1d", "60m", "30m", "15m", "5m"):
        row = tfs.get(tf) or {}
        if row.get("status") == "ok":
            brief.append(f"{tf}:{row.get('behavior')}")
    if brief:
        parts.append("分周期 " + " / ".join(brief))
    if conflict_note:
        parts.append(conflict_note)
    parts.append("价量推断≠真实主力意图，仅供研究复核")
    return "；".join(parts)


def _float_mv_bucket(float_mv: float | None) -> str:
    """流通市值分档：small / mid / large（单位：元）。"""
    if float_mv is None or float_mv != float_mv or float_mv <= 0:
        return "mid"
    # 若数值像「亿元」量级（常见错误单位），放大到元
    mv = float_mv
    if mv < 1e6:
        mv *= 1e8
    if mv < _FLOAT_MV_SMALL:
        return "small"
    if mv >= _FLOAT_MV_LARGE:
        return "large"
    return "mid"


def analyze_turnover_chip(day_bars: list[dict[str, Any]]) -> dict[str, Any]:
    """C 链：换手/成交额代理 + U2 市值分档/量价背离/缩量平台（非真实筹码峰）。"""
    if not day_bars:
        return {"status": "empty", "evidence": [], "intent_flag": INTENT_FLAG}
    window = day_bars[-20:] if len(day_bars) >= 5 else day_bars
    n = len(window)
    turns = [_f(b.get("turnover"), default=float("nan")) for b in window]
    turns_ok = [x for x in turns if x == x]
    amts = [_f(b.get("amount")) for b in window]
    vols = [_f(b.get("volume")) for b in window]
    closes = [_f(b.get("close")) for b in window]
    last = window[-1]
    last_turn = _f(last.get("turnover"), default=float("nan"))
    if last_turn != last_turn and last.get("turnover_rate") is not None:
        last_turn = _f(last.get("turnover_rate"), default=float("nan"))

    float_mv_raw = last.get("float_mv")
    float_mv = _f(float_mv_raw, default=float("nan"))
    if float_mv != float_mv:
        float_mv = None
    bucket = _float_mv_bucket(float_mv)
    thr = _CLIMAX_BY_BUCKET[bucket]

    avg_turn = sum(turns_ok) / len(turns_ok) if turns_ok else 0.0
    turnover_z = (last_turn / avg_turn) if (avg_turn > 0 and last_turn == last_turn) else None
    avg_amt = _sma(amts, n) or 1.0
    amt_ratio = _f(last.get("amount")) / avg_amt if avg_amt > 0 else None
    avg_vol = _sma(vols, n) or 1.0
    vol_ratio = _f(last.get("volume")) / avg_vol if avg_vol > 0 else None

    climax = bool(
        (turnover_z is not None and turnover_z >= thr["turnover_z"])
        or (amt_ratio is not None and amt_ratio >= thr["amt_z"])
        or (last_turn == last_turn and last_turn >= thr["turnover_abs"])
    )

    # amt_price_div：收盘近窗内高位，但成交额相对峰值回落
    amt_price_div = False
    if n >= 5 and closes[-1] > 0:
        hi = max(closes)
        near_high = closes[-1] >= hi * 0.98
        peak_amt = max(amts) if amts else 0.0
        recent_amt = _sma(amts, min(3, n))
        if near_high and peak_amt > 0 and recent_amt < peak_amt * 0.65:
            amt_price_div = True

    # dry_up：缩量平台（额量双低 + 波幅不大）
    ret_win = (closes[-1] / closes[0] - 1.0) if closes[0] > 0 else 0.0
    dry_up = bool(
        amt_ratio is not None
        and amt_ratio <= 0.65
        and vol_ratio is not None
        and vol_ratio <= 0.70
        and abs(ret_win) <= 0.06
    )

    # amplitude_stress：近 5 日振幅相对全窗中位
    amps: list[float] = []
    for b in window:
        amp = b.get("amplitude")
        if amp is not None:
            amps.append(_f(amp))
        else:
            h, low, c = _f(b.get("high")), _f(b.get("low")), _f(b.get("close"))
            if c > 0 and h >= low:
                amps.append((h - low) / c * 100.0)
    amplitude_stress = False
    amp_pctile = None
    if len(amps) >= 5:
        recent_amp = sum(amps[-5:]) / 5.0
        ordered = sorted(amps)
        mid = ordered[len(ordered) // 2]
        amp_pctile = recent_amp / mid if mid > 0 else None
        amplitude_stress = bool(amp_pctile is not None and amp_pctile >= 1.6)

    # close_loc：近 5 日收盘在当日振幅中的位置（0=最低，1=最高）；供 P2 天量误杀门控
    locs: list[float] = []
    for b in window[-min(5, n) :]:
        h, low, c = _f(b.get("high")), _f(b.get("low")), _f(b.get("close"))
        rng = h - low
        if rng <= 1e-12:
            locs.append(0.5)
        else:
            locs.append((c - low) / rng)
    close_loc = round(sum(locs) / len(locs), 4) if locs else None

    evidence = [
        {"field": "turnover", "value": None if last_turn != last_turn else round(last_turn, 3)},
        {"field": "turnover_z", "value": None if turnover_z is None else round(turnover_z, 3)},
        {"field": "amt_ratio", "value": None if amt_ratio is None else round(amt_ratio, 3)},
        {"field": "climax_turnover", "value": climax},
        {"field": "amt_price_div", "value": amt_price_div},
        {"field": "dry_up", "value": dry_up},
        {"field": "float_mv_bucket", "value": bucket},
        {"field": "amplitude_stress", "value": amplitude_stress},
        {"field": "amp_pctile", "value": None if amp_pctile is None else round(amp_pctile, 3)},
        {"field": "close_loc", "value": close_loc},
        {"field": "float_mv", "value": float_mv},
        {"field": "climax_threshold", "value": thr},
    ]
    status = "ok" if (turns_ok or amt_ratio is not None) else "empty"
    return {
        "status": status,
        "turnover": None if last_turn != last_turn else round(last_turn, 3),
        "turnover_z": None if turnover_z is None else round(turnover_z, 3),
        "amt_ratio": None if amt_ratio is None else round(amt_ratio, 3),
        "climax_turnover": climax,
        "amt_price_div": amt_price_div,
        "dry_up": dry_up,
        "float_mv_bucket": bucket,
        "amplitude_stress": amplitude_stress,
        "amp_pctile": None if amp_pctile is None else round(amp_pctile, 3),
        "close_loc": close_loc,
        "float_mv": float_mv,
        "evidence": evidence,
        "intent_flag": INTENT_FLAG,
        "note": "换手代理≠真实筹码分布；高潮阈值按流通市值分档；close_loc 供出货门控",
    }


def analyze_capital_flow(
    fund_rows: list[dict[str, Any]],
    *,
    day_bars: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """B 链：分单资金（元）+ U1 结构特征。缺数据 → empty。"""
    if not fund_rows:
        return {"status": "empty", "evidence": [], "intent_flag": INTENT_FLAG}
    rows = [dict(r) for r in fund_rows[-15:]]
    # 日K 成交额按日期索引，供 mrs / 规模归一
    amt_by_day: dict[str, float] = {}
    for b in day_bars or []:
        d = str(b.get("date") or "").replace("-", "")[:8]
        if len(d) == 8:
            amt_by_day[d] = _f(b.get("amount"))
            iso = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            amt_by_day[iso] = _f(b.get("amount"))

    mains: list[float] = []
    retails: list[float] = []
    jumbos: list[float] = []
    for r in rows:
        super_i = _f(r.get("super_inflow"))
        big_i = _f(r.get("big_inflow"))
        mid_i = _f(r.get("mid_inflow"))
        small_i = _f(r.get("small_inflow"))
        main = super_i + big_i
        if r.get("main_force_inflow") is not None:
            main = _f(r.get("main_force_inflow"))
        retail = mid_i + small_i
        if r.get("retail_inflow") is not None:
            retail = _f(r.get("retail_inflow"))
        mains.append(main)
        retails.append(retail)
        jumbos.append(super_i)
        r["_main"] = main
        r["_retail"] = retail
        r["_jumbo"] = super_i
    last = rows[-1]
    main_last = _f(last.get("_main"))
    retail_last = _f(last.get("_retail"))
    jumbo_last = _f(last.get("_jumbo"))
    streak = 0
    for m in reversed(mains):
        if m > 0:
            streak += 1
        else:
            break
    pct = last.get("change_pct")
    if pct is None:
        pct = last.get("pct_chg")
    pct_f = _f(pct, default=float("nan"))
    div = "none"
    if pct_f == pct_f:
        if pct_f > 0.5 and main_last < 0:
            div = "price_up_fund_out"
        elif pct_f < -0.5 and main_last > 0:
            div = "price_down_fund_in"

    # mrs_proxy / amount_norm_main
    day_key = str(last.get("trade_date") or last.get("date") or "")
    amount = amt_by_day.get(day_key) or amt_by_day.get(day_key.replace("-", "")[:8]) or 0.0
    if amount <= 0:
        amount = _f(last.get("amount"))
    mrs_proxy = None
    amount_norm_main = None
    if amount > 0:
        mrs_proxy = (main_last - retail_last) / amount * 100.0
        amount_norm_main = main_last / amount * 100.0

    # jumbo_share：超大单占 |主力| 比重
    jumbo_share = None
    abs_main = abs(main_last)
    if abs_main > 1e-6:
        jumbo_share = jumbo_last / abs_main

    # fund_accel：近 3 日主力净额一阶差分均值（元→亿）
    fund_accel = None
    if len(mains) >= 3:
        d1 = mains[-1] - mains[-2]
        d2 = mains[-2] - mains[-3]
        fund_accel = ((d1 + d2) / 2.0) / 1e8

    # retail_contra：主散反向天数占比（近窗）
    contra_n = 0
    for m, ret in zip(mains, retails, strict=False):
        if (m > 0 and ret < 0) or (m < 0 and ret > 0):
            contra_n += 1
    retail_contra = contra_n / len(mains) if mains else 0.0

    # 仅小单推动：主力弱、小单（散户）强推
    retail_driven = bool(
        abs(main_last) < abs(retail_last) * 0.35 and retail_last > 0 and abs_main < 1e7
    )

    main_yi = main_last / 1e8
    evidence = [
        {"field": "main_net_yi", "value": round(main_yi, 4)},
        {"field": "retail_net_yi", "value": round(retail_last / 1e8, 4)},
        {"field": "main_pos_streak", "value": streak},
        {"field": "price_fund_div", "value": div},
        {"field": "mrs_proxy", "value": None if mrs_proxy is None else round(mrs_proxy, 4)},
        {"field": "jumbo_share", "value": None if jumbo_share is None else round(jumbo_share, 4)},
        {"field": "fund_accel", "value": None if fund_accel is None else round(fund_accel, 4)},
        {"field": "retail_contra", "value": round(retail_contra, 3)},
        {"field": "amount_norm_main", "value": None if amount_norm_main is None else round(amount_norm_main, 4)},
        {"field": "retail_driven", "value": retail_driven},
        {"field": "asof", "value": last.get("trade_date") or last.get("date")},
        {"field": "days", "value": len(rows)},
    ]
    return {
        "status": "ok",
        "main_net_yi": round(main_yi, 4),
        "main_pos_streak": streak,
        "price_fund_div": div,
        "mrs_proxy": None if mrs_proxy is None else round(mrs_proxy, 4),
        "jumbo_share": None if jumbo_share is None else round(jumbo_share, 4),
        "fund_accel": None if fund_accel is None else round(fund_accel, 4),
        "retail_contra": round(retail_contra, 3),
        "amount_norm_main": None if amount_norm_main is None else round(amount_norm_main, 4),
        "retail_driven": retail_driven,
        "evidence": evidence,
        "intent_flag": INTENT_FLAG,
        "note": "分单资金为券商口径推断，≠真实主力账户；U1 含 MRS/超大单/加速度",
    }


def _lb_stage_from_context(ctx: dict[str, Any]) -> tuple[str, int | None]:
    """连板阶段：none / first / mid / end；并返回当前可见高度。"""
    lbts: int | None = None
    ladder = ctx.get("on_ladder")
    if isinstance(ladder, dict):
        raw = ladder.get("lbts")
        if raw is not None:
            try:
                lbts = int(raw)
            except (TypeError, ValueError):
                lbts = None
        ladder_hit = True
    else:
        ladder_hit = bool(ladder)

    if lbts is None:
        for row in list(ctx.get("zt_history") or [])[:5]:
            if not isinstance(row, dict):
                continue
            raw = row.get("lbts")
            if raw is None:
                continue
            try:
                v = int(raw)
            except (TypeError, ValueError):
                continue
            if lbts is None or v > lbts:
                lbts = v

    if lbts is None or lbts <= 0:
        if ladder_hit:
            return "first", 1
        return "none", None
    if lbts <= 1:
        return "first", lbts
    if lbts <= 3:
        return "mid", lbts
    return "end", lbts


def analyze_context(
    day_bars: list[dict[str, Any]],
    *,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """D 链：涨停逼近 / 天梯 / 题材热度 / 板块分位（U3）。"""
    ctx = context or {}
    last = day_bars[-1] if day_bars else {}
    pct = _f(last.get("pct_chg"), default=float("nan"))
    if pct != pct and last.get("pre_close") and last.get("close"):
        pre = _f(last.get("pre_close"))
        if pre > 0:
            pct = (_f(last.get("close")) / pre - 1.0) * 100.0
    code = str(ctx.get("code") or last.get("code") or "")
    # 粗阈值：688/300 → 20cm，其余主板 10cm
    limit_thr = 19.5 if code.startswith(("300", "301", "688")) else 9.5
    near_limit = bool(pct == pct and pct >= limit_thr * 0.92)
    zt_hist = list(ctx.get("zt_history") or [])
    zt_recent = len(zt_hist)
    on_ladder = bool(ctx.get("on_ladder"))
    lb_stage, lbts = _lb_stage_from_context(ctx)

    theme_heat_raw = ctx.get("theme_heat")
    theme_heat = None
    if theme_heat_raw is not None:
        th = _f(theme_heat_raw, default=float("nan"))
        if th == th:
            theme_heat = round(th, 3)

    board_rank_raw = ctx.get("board_rank_pct")
    board_rank_pct = None
    if board_rank_raw is not None:
        br = _f(board_rank_raw, default=float("nan"))
        if br == br:
            board_rank_pct = round(max(0.0, min(1.0, br)), 4)

    theme_fund_raw = ctx.get("theme_fund_flow")
    theme_fund_flow = None
    if theme_fund_raw is not None:
        tf = _f(theme_fund_raw, default=float("nan"))
        if tf == tf:
            theme_fund_flow = round(tf, 4)

    theme_summary = str(ctx.get("theme_summary") or "").strip() or None
    board_rank_meta = dict(ctx.get("board_rank_meta") or {}) if isinstance(
        ctx.get("board_rank_meta"), dict
    ) else {}

    gaps: list[str] = []
    if not zt_hist and not on_ladder:
        gaps.append("zt_history_empty")
    if theme_heat is None:
        gaps.append("theme_heat_missing")
    if theme_fund_flow is None:
        gaps.append("theme_fund_flow_missing")
    if board_rank_pct is None:
        gap_br = str(board_rank_meta.get("gap") or "board_rank_pct_missing")
        gaps.append(gap_br)
    if not theme_summary:
        gaps.append("theme_summary_missing")

    has_extra = any(
        v is not None for v in (theme_heat, board_rank_pct, theme_fund_flow, theme_summary)
    ) or lb_stage != "none"
    if zt_hist or on_ladder or (has_extra and day_bars):
        status = "ok"
    elif day_bars or has_extra:
        status = "partial"
    else:
        status = "empty"

    evidence = [
        {"field": "near_limit", "value": near_limit},
        {"field": "pct_chg", "value": None if pct != pct else round(pct, 3)},
        {"field": "zt_recent", "value": zt_recent},
        {"field": "on_ladder", "value": on_ladder},
        {"field": "lb_stage", "value": lb_stage},
        {"field": "lbts", "value": lbts},
        {"field": "theme_heat", "value": theme_heat},
        {"field": "board_rank_pct", "value": board_rank_pct},
        {"field": "theme_fund_flow", "value": theme_fund_flow},
        {"field": "theme_summary", "value": theme_summary},
    ]
    note = "语境层只读注入；题材热度/板块分位缺省时不影响价量主判"
    if gaps and status == "partial":
        note += "；缺口 " + "、".join(gaps[:4])
    elif gaps and status == "ok" and board_rank_pct is None:
        note += "；板块分位未注入（" + str(board_rank_meta.get("gap") or "missing") + "）"

    return {
        "status": status,
        "near_limit": near_limit,
        "pct_chg": None if pct != pct else round(pct, 3),
        "zt_recent": zt_recent,
        "on_ladder": on_ladder,
        "lb_stage": lb_stage,
        "lbts": lbts,
        "theme_heat": theme_heat,
        "board_rank_pct": board_rank_pct,
        "theme_fund_flow": theme_fund_flow,
        "theme_summary": theme_summary,
        "limit_threshold": limit_thr,
        "gaps": gaps,
        "board_rank_meta": board_rank_meta or None,
        "evidence": evidence,
        "intent_flag": INTENT_FLAG,
        "note": note,
    }


def apply_layer_adjustments(
    primary: str,
    confidence: str,
    *,
    capital: dict[str, Any],
    turnover: dict[str, Any],
    context: dict[str, Any],
    microstructure: dict[str, Any] | None = None,
    chip_model: dict[str, Any] | None = None,
    session_flow: dict[str, Any] | None = None,
    structure: dict[str, Any] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """用 B/C/D/E + chip_model/session_flow/structure 修正主结论与置信度（不凭空发明标签）。"""
    adjustments: list[dict[str, Any]] = []
    conf_rank = {"低": 0, "中": 1, "高": 2}
    conf_i = conf_rank.get(confidence, 0)
    behavior = primary
    micro = microstructure or {}
    chip_m = chip_model or {}
    sess = session_flow or {}
    struct = structure or {}

    div = str((capital or {}).get("price_fund_div") or "none")
    streak = int((capital or {}).get("main_pos_streak") or 0)
    mrs = capital.get("mrs_proxy")
    mrs_f = _f(mrs, default=float("nan")) if mrs is not None else float("nan")
    accel = capital.get("fund_accel")
    accel_f = _f(accel, default=float("nan")) if accel is not None else float("nan")
    jumbo = capital.get("jumbo_share")
    jumbo_f = _f(jumbo, default=float("nan")) if jumbo is not None else float("nan")
    retail_driven = bool((capital or {}).get("retail_driven"))
    climax = bool((turnover or {}).get("climax_turnover"))
    amt_price_div = bool((turnover or {}).get("amt_price_div"))
    dry_up = bool((turnover or {}).get("dry_up"))
    amp_stress = bool((turnover or {}).get("amplitude_stress"))
    close_loc_raw = (turnover or {}).get("close_loc")
    close_loc_f = (
        _f(close_loc_raw, default=float("nan")) if close_loc_raw is not None else float("nan")
    )
    # P2：收盘偏弱（≤0.45）才视为「天量可改出货」的价位门控
    weak_close = bool(close_loc_f == close_loc_f and close_loc_f <= 0.45)
    near_limit = bool((context or {}).get("near_limit"))
    lb_stage = str((context or {}).get("lb_stage") or "none")
    theme_heat = (context or {}).get("theme_heat")
    theme_heat_f = (
        _f(theme_heat, default=float("nan")) if theme_heat is not None else float("nan")
    )
    board_rank = (context or {}).get("board_rank_pct")
    board_rank_f = (
        _f(board_rank, default=float("nan")) if board_rank is not None else float("nan")
    )
    theme_fund = (context or {}).get("theme_fund_flow")
    theme_fund_f = (
        _f(theme_fund, default=float("nan")) if theme_fund is not None else float("nan")
    )

    def bump(delta: int, rule: str, note: str) -> None:
        nonlocal conf_i
        conf_i = max(0, min(2, conf_i + delta))
        adjustments.append({"rule": rule, "note": note, "delta": delta})

    if capital.get("status") == "ok":
        if behavior in ("拉升", "抢筹") and div == "price_up_fund_out":
            behavior = "出货"
            bump(-1, "fund_div_distribution", "价涨资金流出，倾向出货解读")
        elif behavior == "洗盘" and (div == "price_down_fund_in" or streak >= 2):
            bump(+1, "fund_confirm_wash", "洗盘结构且资金回补")
        elif behavior == "加仓" and streak >= 3:
            bump(+1, "fund_streak_accum", "主力净流入连续为正")
        elif behavior == "出货" and div == "price_up_fund_out":
            bump(+1, "fund_confirm_dist", "价量出货与资金背离同向")
        elif behavior in ("拉升", "加仓") and streak == 0 and div == "none":
            bump(-1, "fund_not_confirm", "价量偏多但资金未确认")

        # U1 + P2：MRS 改出货需阈值更严或叠加连续/背离确认，避免误杀强势股
        if mrs_f == mrs_f:
            if mrs_f >= 3.0 and behavior in ("加仓", "观望", "洗盘"):
                if behavior == "观望":
                    behavior = "加仓"
                bump(+1, "mrs_strong_in", "MRS 代理偏强，强化流入解读")
            elif mrs_f <= -1.5 and behavior in ("拉升", "抢筹"):
                if streak == 0 or div == "price_up_fund_out" or climax:
                    behavior = "出货"
                    bump(-1, "mrs_strong_out", "MRS 代理偏空且无连续流入/叠加背离，改读出货")
                else:
                    bump(-1, "mrs_out_warn", "MRS 偏空但流入仍有连续，仅降权不改出货")
            elif mrs_f <= -1.0 and behavior == "出货":
                bump(+1, "mrs_confirm_dist", "MRS 代理确认流出")

        if accel_f == accel_f and accel_f >= 0.5 and near_limit:
            if behavior in ("拉升", "加仓", "观望"):
                behavior = "抢筹"
            bump(+1, "fund_accel_scramble", "资金加速度陡升且近涨停，强化抢筹")

        if jumbo_f == jumbo_f and jumbo_f >= 0.65 and behavior in ("抢筹", "拉升"):
            bump(+1, "jumbo_dominant", "超大单主导流入")

        if retail_driven and behavior == "抢筹":
            behavior = "观望"
            bump(-1, "retail_driven_block", "仅小单推动上涨，不升抢筹")

    fund_weak = div == "price_up_fund_out" or (
        mrs_f == mrs_f and mrs_f <= -1.0 and capital.get("status") == "ok"
    )

    # U2 + P2：天量/量价背离改出货需 close_loc 弱或资金背离，防误杀强势股
    if turnover.get("status") == "ok":
        if climax:
            if behavior == "拉升":
                if weak_close or fund_weak or amt_price_div:
                    behavior = "出货"
                    bump(-1, "climax_forces_dist", "天量+收盘偏弱/资金背离，拉升改读出货嫌疑")
                else:
                    bump(-1, "climax_turnover_warn", "天量但收盘仍强且资金未背离，仅降权不改出货")
            elif behavior == "加仓":
                bump(-1, "climax_turnover_warn", "天量换手，加仓置信度下调")
            elif behavior == "抢筹" and near_limit:
                bump(+1, "climax_scramble", "逼近涨停+换手高潮，强化抢筹")

        if amt_price_div and behavior in ("拉升", "抢筹", "加仓"):
            if climax or fund_weak or weak_close:
                behavior = "出货"
                bump(-1, "amt_price_div_dist", "价近新高而额递减，且叠加天量/资金弱/收盘弱，偏出货")
            else:
                bump(-1, "amt_price_div_warn", "量价背离但未叠加天量/资金背离/收盘弱，仅降权")

        if dry_up and behavior in ("观望", "洗盘"):
            if behavior == "观望":
                behavior = "加仓"
            bump(+1, "dry_up_accum", "缩量平台，倾向吸筹/洗盘后半")
        elif dry_up and behavior == "加仓":
            bump(+1, "dry_up_confirm_accum", "缩量确认加仓结构")

        if amp_stress and behavior in ("观望", "加仓"):
            if behavior == "观望":
                behavior = "洗盘"
            bump(+1 if behavior == "洗盘" else 0, "amp_stress_wash", "振幅压力抬升，倾向洗盘解读")

    if context.get("status") in ("ok", "partial"):
        if near_limit:
            if behavior in ("抢筹", "拉升"):
                bump(+1, "near_limit_thrust", "逼近涨停强化攻击性解读")
            elif behavior == "出货":
                bump(-1, "near_limit_vs_dist", "仍逼近涨停，出货置信度下调")

        # U3：连板阶段 / 题材热度 / 板块分位 / 题材资金冲突
        if lb_stage == "first" and behavior in ("抢筹", "拉升"):
            bump(+1, "lb_first_thrust", "首板/低位连板，强化攻击性解读")
        elif lb_stage == "end" and behavior in ("抢筹", "拉升"):
            if climax or amt_price_div:
                behavior = "出货"
                bump(-1, "lb_end_dist", "高位末板+量价转弱，改读出货嫌疑")
            else:
                bump(-1, "lb_end_warn", "高位末板，攻击性解读降权")
        elif lb_stage == "end" and behavior == "出货":
            bump(+1, "lb_end_confirm_dist", "末板语境确认出货")

        if theme_heat_f == theme_heat_f:
            if theme_heat_f >= 60 and behavior in ("抢筹", "拉升", "加仓"):
                bump(+1, "theme_heat_boost", "题材热度偏高，强化多头语境")
            elif theme_heat_f <= 20 and behavior in ("抢筹", "拉升"):
                bump(-1, "theme_heat_fade", "题材热度偏低，攻击性解读降权")

        if board_rank_f == board_rank_f and board_rank_f < 0.30 and behavior == "拉升":
            bump(-1, "board_weak_rally", "弱于板块涨跌分位，拉升降权")

        if theme_fund_f == theme_fund_f:
            if theme_fund_f > 0 and behavior == "出货":
                bump(0, "theme_fund_conflict_dist", "个股偏出货但题材资金仍流入，冲突注记")
            elif theme_fund_f < 0 and behavior in ("拉升", "抢筹"):
                bump(-1, "theme_fund_out_vs_thrust", "题材资金流出，攻击性解读降权")

    # U4：微观盘口（仅 status=ok 时生效）
    if micro.get("status") == "ok":
        if micro.get("sweep_buy") and behavior in ("抢筹", "拉升", "观望"):
            if behavior == "观望":
                behavior = "抢筹"
            bump(+1, "micro_sweep_buy", "分笔偏扫买，强化抢筹/拉升")
        if micro.get("dump_sell") and behavior in ("拉升", "抢筹"):
            behavior = "出货"
            bump(-1, "micro_dump_sell", "分笔偏砸盘，改读出货嫌疑")
        if micro.get("auction_weak") and behavior in ("抢筹", "拉升"):
            bump(-1, "micro_auction_weak", "竞价高开量弱，攻击性降权")
        if micro.get("auction_strong") and behavior in ("抢筹", "拉升", "加仓"):
            bump(+1, "micro_auction_strong", "竞价强开，强化多头语境")
        accel_i = micro.get("fund_accel_intra")
        accel_i_f = _f(accel_i, default=float("nan")) if accel_i is not None else float("nan")
        if accel_i_f == accel_i_f and accel_i_f >= 0.3 and near_limit:
            if behavior in ("加仓", "观望", "拉升"):
                behavior = "抢筹"
            bump(+1, "micro_fund_accel_scramble", "分钟资金陡升且近涨停，强化抢筹")
        if micro.get("billboard_bias") == "out" and behavior in ("拉升", "抢筹", "出货"):
            if behavior != "出货":
                bump(-1, "micro_billboard_out", "龙虎榜偏卖（T+1），攻击性降权")
            else:
                bump(+1, "micro_billboard_confirm_dist", "龙虎榜偏卖确认出货语境")
        if micro.get("margin_crowded") and behavior in ("抢筹", "拉升"):
            bump(-1, "micro_margin_crowded", "两融拥挤抬升，短线兑现风险提示")

    # V2.1：CYQ chip_model（仅确认/降权，不单独定性六类）
    if chip_m.get("status") == "ok":
        phase = str(chip_m.get("phase") or "unknown")
        slope = chip_m.get("slope_pct")
        slope_f = _f(slope, default=float("nan")) if slope is not None else float("nan")
        climax = bool((turnover or {}).get("climax_turnover"))
        if phase == "wash" and behavior in ("洗盘", "观望", "加仓"):
            if behavior == "观望":
                behavior = "洗盘"
            bump(+1, "chip_phase_wash", "CYQ 阶段偏洗盘，强化洗盘/吸筹解读")
        elif phase == "accumulate" and behavior in ("加仓", "观望", "洗盘"):
            if behavior == "观望":
                behavior = "加仓"
            bump(+1, "chip_phase_accum", "CYQ 阶段偏吸筹，强化加仓解读")
        elif phase == "markup" and behavior in ("拉升", "抢筹", "加仓"):
            bump(+1, "chip_phase_markup", "CYQ 阶段偏拉升，强化攻击性解读")
        elif phase == "distribute" and behavior in ("拉升", "抢筹"):
            if climax or bool((turnover or {}).get("amt_price_div")):
                behavior = "出货"
                bump(-1, "chip_phase_dist", "CYQ 派发+量价转弱，改读出货嫌疑")
            else:
                bump(-1, "chip_phase_dist_warn", "CYQ 偏派发，攻击性降权")
        elif phase == "distribute" and behavior == "出货":
            bump(+1, "chip_phase_confirm_dist", "CYQ 派发确认出货语境")

        if slope_f == slope_f:
            if slope_f >= 0.02 and behavior in ("拉升", "抢筹", "加仓"):
                bump(+1, "chip_peak_climb", "筹码主峰上移，强化趋势推进")
            elif slope_f <= -0.02 and behavior in ("拉升", "抢筹") and climax:
                bump(-1, "chip_peak_fade", "主峰下移+天量，攻击性降权")

    # V2.1：会话三段代理（L1_proxy，确认型）
    if sess.get("status") == "ok":
        if sess.get("tail_thrust_proxy") and behavior in ("抢筹", "拉升", "加仓", "观望"):
            if behavior == "观望":
                behavior = "抢筹"
            bump(+1, "session_tail_thrust", "尾盘放量上攻代理，强化抢筹/拉升")
        if sess.get("open_dump_proxy") and behavior in ("拉升", "抢筹"):
            bump(-1, "session_open_dump", "开盘砸盘代理，攻击性降权")
        if sess.get("dominant_session") == "close" and behavior == "出货":
            bump(0, "session_close_vs_dist", "尾盘仍占主导但主结论出货，冲突注记")

    # S0：结构几何层（确认/降权/失效注记，不单独发明买卖指令）
    if struct.get("status") in ("ok", "partial") and struct.get("ok"):
        pos = str(struct.get("pos") or "unknown")
        stance = str(struct.get("stance") or "")
        inv = struct.get("invalidation")
        last_close = struct.get("last_close")
        broken = False
        try:
            if inv is not None and last_close is not None:
                inv_f = float(inv)
                lc_f = float(last_close)
                if pos == "above" and lc_f < inv_f:
                    broken = True
                elif pos == "below" and lc_f > inv_f:
                    broken = True
                elif pos == "inside" and lc_f < inv_f:
                    broken = True
        except (TypeError, ValueError):
            broken = False

        if broken and behavior in ("拉升", "抢筹", "加仓"):
            bump(-1, "struct_invalidation_warn", "价格触及结构失效参考，攻击性降权")
        elif pos == "inside" and behavior in ("拉升", "抢筹"):
            bump(-1, "struct_inside_zs", "价格仍在中枢内，攻击性降权（偏震荡）")
        elif pos == "inside" and behavior in ("观望", "洗盘"):
            if behavior == "观望":
                behavior = "洗盘"
            bump(+1, "struct_inside_wash", "中枢内震荡，倾向洗盘解读")
        elif pos == "above" and stance == "leave_up" and behavior in ("加仓", "拉升", "抢筹", "观望"):
            if behavior == "观望":
                behavior = "加仓"
            bump(+1, "struct_leave_up", "中枢上离开，强化加仓/拉升结构位")
        elif pos == "below" and stance == "leave_down" and behavior in ("拉升", "抢筹"):
            bump(-1, "struct_leave_down", "中枢下离开，攻击性降权")
        elif pos == "below" and behavior == "出货":
            bump(+1, "struct_below_confirm_dist", "中枢下方与出货同向确认")

    # 观望不因资金强行改写，除非原结论被明确改写
    if primary == "观望" and behavior == "观望" and capital.get("status") == "ok":
        if streak >= 3 and div == "price_down_fund_in":
            behavior = "加仓"
            bump(0, "fund_override_watch_accum", "价跌资金进，观望改加仓嫌疑")
        elif div == "price_up_fund_out" and climax:
            behavior = "出货"
            bump(0, "fund_override_watch_dist", "价涨资出+天量，观望改出货嫌疑")
        elif mrs_f == mrs_f and mrs_f >= 3.0 and streak >= 2:
            behavior = "加仓"
            bump(0, "mrs_override_watch_accum", "MRS 强且连续流入，观望改加仓嫌疑")

    conf_names = ("低", "中", "高")
    return behavior, conf_names[conf_i], adjustments


def analyze_chip_dist(
    *,
    cost_distribution: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """可选筹码成本分布层（P2 vendor 轨）。无外部数据源时整块 hidden，禁止伪筹码峰。"""
    rows = [r for r in list(cost_distribution or []) if isinstance(r, dict)]
    if not rows:
        return {
            "status": "hidden",
            "enabled": False,
            "evidence": [],
            "intent_flag": INTENT_FLAG,
            "note": "无外部成本分布数据源；与换手代理/chip_model 分名；禁止伪筹码峰",
        }
    # 仅透传只读摘要，不做峰谷臆造
    peaks = []
    for r in rows[:8]:
        price = r.get("price") or r.get("cost")
        share = r.get("share") or r.get("ratio") or r.get("pct")
        if price is None:
            continue
        peaks.append({
            "price": _f(price),
            "share": None if share is None else _f(share),
        })
    return {
        "status": "ok" if peaks else "empty",
        "enabled": True,
        "source": "vendor",
        "peaks": peaks,
        "evidence": [{"field": "peaks_n", "value": len(peaks)}],
        "intent_flag": INTENT_FLAG,
        "note": "外部成本分布只读透传≠真实持仓结构",
    }


def _prep_cyq_bars(day_bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为 CYQ 补齐 date/turnover；缺换手时尝试用流通股本推算。"""
    out: list[dict[str, Any]] = []
    for b in day_bars:
        row = dict(b)
        d = str(row.get("date") or row.get("datetime") or "").replace("-", "")[:8]
        if len(d) == 8 and d.isdigit():
            row["date"] = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        turn = row.get("turnover")
        if turn is None:
            turn = row.get("turnover_rate")
        if turn is None:
            float_mv = _f(row.get("float_mv"), default=float("nan"))
            close = _f(row.get("close"), default=float("nan"))
            vol = _f(row.get("volume"))
            if float_mv == float_mv and float_mv > 0 and close == close and close > 0 and vol > 0:
                # float_mv 若像亿元则放大
                mv = float_mv * 1e8 if float_mv < 1e6 else float_mv
                shares = mv / close
                if shares > 0:
                    row["turnover"] = min(1.0, vol / shares)
        out.append(row)
    return out


def analyze_chip_model(day_bars: list[dict[str, Any]]) -> dict[str, Any]:
    """CYQ 模型轨筹码层（峰迁移/阶段）。声明 source=cyq_v1，≠真实持仓。"""
    if not day_bars or len(day_bars) < 20:
        return {
            "status": "empty",
            "enabled": False,
            "source": "cyq_v1",
            "evidence": [],
            "intent_flag": INTENT_FLAG,
            "gaps": ["insufficient_bars"],
            "note": "日K不足 20 根，无法计算 CYQ 模型",
        }
    try:
        from quant.chips.report import build_chip_report

        bars = _prep_cyq_bars(day_bars)
        # 至少若干根有换手
        has_turn = sum(
            1
            for b in bars
            if b.get("turnover") is not None or b.get("turnover_rate") is not None
        )
        if has_turn < 15:
            return {
                "status": "empty",
                "enabled": False,
                "source": "cyq_v1",
                "evidence": [],
                "intent_flag": INTENT_FLAG,
                "gaps": ["turnover_missing"],
                "note": "日K缺换手率，CYQ 模型跳过（非伪峰）",
            }
        report = build_chip_report(bars, histogram=False, min_bars=20)
    except Exception as exc:
        logger.debug("chip_model failed: %s", exc, exc_info=True)
        return {
            "status": "empty",
            "enabled": False,
            "source": "cyq_v1",
            "evidence": [],
            "intent_flag": INTENT_FLAG,
            "gaps": ["cyq_error"],
            "note": f"CYQ 计算失败：{exc}",
        }
    if not report.get("ok"):
        return {
            "status": "empty",
            "enabled": False,
            "source": "cyq_v1",
            "evidence": [],
            "intent_flag": INTENT_FLAG,
            "gaps": ["cyq_insufficient"],
            "note": str(report.get("error") or "CYQ 窗口不足"),
        }
    phase = report.get("phase") if isinstance(report.get("phase"), dict) else {}
    mig = report.get("migration") if isinstance(report.get("migration"), dict) else {}
    morph = report.get("morphology") if isinstance(report.get("morphology"), dict) else {}
    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    transport = report.get("capital_transport") if isinstance(report.get("capital_transport"), dict) else {}
    peaks = list(report.get("peaks") or [])[:3]
    phase_name = str(phase.get("phase") or "unknown")
    slope_pct = mig.get("slope_pct")
    net_up = transport.get("net_up")
    profit_ratio = metrics.get("profit_ratio")
    evidence = [
        {"field": "phase", "value": phase_name},
        {"field": "phase_confidence", "value": phase.get("confidence")},
        {"field": "slope_pct", "value": None if slope_pct is None else round(_f(slope_pct), 4)},
        {"field": "net_up", "value": None if net_up is None else round(_f(net_up), 4)},
        {"field": "profit_ratio", "value": None if profit_ratio is None else round(_f(profit_ratio), 4)},
        {"field": "shape", "value": morph.get("shape")},
        {"field": "peaks_n", "value": len(peaks)},
    ]
    return {
        "status": "ok",
        "enabled": True,
        "source": "cyq_v1",
        "asof": report.get("asof"),
        "phase": phase_name,
        "phase_confidence": phase.get("confidence"),
        "slope_pct": None if slope_pct is None else round(_f(slope_pct), 4),
        "net_up": None if net_up is None else round(_f(net_up), 4),
        "profit_ratio": None if profit_ratio is None else round(_f(profit_ratio), 4),
        "shape": morph.get("shape"),
        "primary_peak": peaks[0].get("price") if peaks else None,
        "peaks": peaks,
        "evidence": evidence,
        "intent_flag": INTENT_FLAG,
        "note": "CYQ 换手衰减概率模型≠真实持仓；与 chip_dist(vendor) 分名",
    }


def _parse_hhmm(bar: dict[str, Any]) -> int | None:
    """从分钟 bar 提取 HHMM 整数；失败返回 None。"""
    raw = str(bar.get("datetime") or bar.get("date") or bar.get("time") or "")
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) >= 14:
        return int(digits[8:12])
    if len(digits) == 12:
        return int(digits[8:12])
    if ":" in raw:
        # 2026-01-02 10:00 / 10:00:00
        part = raw.split()[-1] if " " in raw else raw
        bits = part.split(":")
        if len(bits) >= 2 and bits[0].isdigit() and bits[1].isdigit():
            return int(bits[0]) * 100 + int(bits[1])
    return None


def _bar_day_key(bar: dict[str, Any]) -> str:
    raw = str(bar.get("datetime") or bar.get("date") or "")
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    return raw.replace("-", "")[:8]


def analyze_session_flow_proxy(
    minute_bars: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """分钟 K 会话三段资金**代理**（非真实分时资金表）。

    本机 StockDB 无分钟资金表时的 L1 代理：开盘30m / 午盘 / 尾盘30m 的额占比与涨跌贡献。
    字段一律可标 proxy；禁止展示成真实分时净流入。
    """
    bars = [b for b in list(minute_bars or []) if isinstance(b, dict)]
    if len(bars) < 3:
        return {
            "status": "empty",
            "level": "L1_proxy",
            "evidence": [],
            "gaps": ["minute_bars_insufficient"],
            "intent_flag": INTENT_FLAG,
            "note": "分钟K不足，会话资金代理不可用（本机无分钟资金表）",
        }
    # 取最近交易日
    last_day = _bar_day_key(bars[-1])
    day_bars = [b for b in bars if _bar_day_key(b) == last_day]
    if len(day_bars) < 3:
        day_bars = bars[-48:]

    segs: dict[str, list[dict[str, Any]]] = {"open": [], "mid": [], "close": []}
    unparsed = 0
    for b in day_bars:
        hhmm = _parse_hhmm(b)
        if hhmm is None:
            unparsed += 1
            continue
        if 930 <= hhmm < 1000:
            segs["open"].append(b)
        elif 1000 <= hhmm < 1430:
            # 午休时段并入 mid（多数分钟源已无 1130-1300）
            if 1130 <= hhmm < 1300:
                continue
            segs["mid"].append(b)
        elif 1430 <= hhmm <= 1500:
            segs["close"].append(b)

    def _seg_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"amount": 0.0, "ret": None, "n": 0, "amount_share": None}
        amt = sum(_f(r.get("amount")) or _f(r.get("volume")) * _f(r.get("close")) for r in rows)
        o0 = _f(rows[0].get("open") or rows[0].get("close"))
        c1 = _f(rows[-1].get("close"))
        ret = (c1 / o0 - 1.0) if o0 > 0 else None
        return {"amount": amt, "ret": ret, "n": len(rows), "amount_share": None}

    stats = {k: _seg_stats(v) for k, v in segs.items()}
    total_amt = sum(float(s["amount"] or 0.0) for s in stats.values())
    for s in stats.values():
        if total_amt > 0:
            s["amount_share"] = round(float(s["amount"]) / total_amt, 4)
        if s["ret"] is not None:
            s["ret"] = round(_f(s["ret"]), 4)
        s["amount"] = round(float(s["amount"]), 2)

    # 符号额贡献代理：涨跌方向 × 额占比
    for s in stats.values():
        share = s.get("amount_share")
        ret = s.get("ret")
        if share is None or ret is None:
            s["flow_proxy"] = None
        else:
            s["flow_proxy"] = round((1.0 if ret >= 0 else -1.0) * float(share), 4)

    ranked = sorted(
        ((k, stats[k]) for k in ("open", "mid", "close")),
        key=lambda kv: abs(_f(kv[1].get("flow_proxy"), 0.0)),
        reverse=True,
    )
    dominant = ranked[0][0] if ranked and ranked[0][1].get("n") else None
    close_s = stats["close"]
    open_s = stats["open"]
    tail_thrust = bool(
        close_s.get("n")
        and close_s.get("ret") is not None
        and _f(close_s["ret"]) >= 0.005
        and _f(close_s.get("amount_share"), 0) >= 0.22
    )
    open_dump = bool(
        open_s.get("n")
        and open_s.get("ret") is not None
        and _f(open_s["ret"]) <= -0.008
        and _f(open_s.get("amount_share"), 0) >= 0.18
    )
    covered = sum(1 for s in stats.values() if s.get("n"))
    if covered == 0:
        return {
            "status": "empty",
            "level": "L1_proxy",
            "evidence": [],
            "gaps": ["hhmm_unparsed" if unparsed else "no_session_bars"],
            "intent_flag": INTENT_FLAG,
            "note": "无法解析分钟时间，会话资金代理失败",
        }
    evidence = [
        {"field": "asof_day", "value": last_day},
        {"field": "dominant_session", "value": dominant},
        {"field": "tail_thrust_proxy", "value": tail_thrust},
        {"field": "open_dump_proxy", "value": open_dump},
        {"field": "open_share", "value": stats["open"].get("amount_share")},
        {"field": "mid_share", "value": stats["mid"].get("amount_share")},
        {"field": "close_share", "value": stats["close"].get("amount_share")},
        {"field": "level", "value": "L1_proxy"},
    ]
    return {
        "status": "ok",
        "level": "L1_proxy",
        "asof_day": last_day,
        "sessions": stats,
        "dominant_session": dominant,
        "tail_thrust_proxy": tail_thrust,
        "open_dump_proxy": open_dump,
        "evidence": evidence,
        "gaps": ["minute_fund_table_absent"],
        "intent_flag": INTENT_FLAG,
        "note": "会话三段为分钟K价量代理≠真实分时资金；本机无分钟资金表",
    }


def analyze_microstructure(
    *,
    ticks: list[dict[str, Any]] | None = None,
    auction: dict[str, Any] | None = None,
    minute_fund: list[dict[str, Any]] | None = None,
    billboard: list[dict[str, Any]] | None = None,
    margin: dict[str, Any] | None = None,
    enabled: bool = False,
    fetch_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """E 链：微观盘口（懒加载）。缺数 → empty/skipped，不拖垮主链路。"""
    if not enabled and not any([ticks, auction, minute_fund, billboard, margin]):
        return {
            "status": "skipped",
            "enabled": False,
            "evidence": [],
            "intent_flag": INTENT_FLAG,
            "note": "微观层默认跳过；传 include_micro=True 或注入 ticks/auction 等",
            "pit": {},
            "gaps": ["not_requested"],
        }

    ticks = list(ticks or [])
    minute_fund = list(minute_fund or [])
    billboard = list(billboard or [])
    auction = dict(auction or {}) if auction else {}
    margin = dict(margin or {}) if margin else {}
    meta = dict(fetch_meta or {})

    sweep_buy = False
    dump_sell = False
    if ticks:
        # 粗代理：主动买额占比 / 大单砸盘
        buy_n = sum(1 for t in ticks if _f(t.get("side") or t.get("bs") or 0) > 0)
        sell_n = sum(1 for t in ticks if _f(t.get("side") or t.get("bs") or 0) < 0)
        vol_buy = sum(_f(t.get("volume") or t.get("vol")) for t in ticks if _f(t.get("side") or t.get("bs") or 0) > 0)
        vol_sell = sum(_f(t.get("volume") or t.get("vol")) for t in ticks if _f(t.get("side") or t.get("bs") or 0) < 0)
        tot = vol_buy + vol_sell
        if tot > 0 and vol_buy / tot >= 0.65 and buy_n >= sell_n:
            sweep_buy = True
        if tot > 0 and vol_sell / tot >= 0.65 and sell_n >= buy_n:
            dump_sell = True

    auction_weak = False
    auction_strong = False
    if auction:
        open_pct = auction.get("open_pct")
        if open_pct is None and auction.get("open") is not None and auction.get("pre_close"):
            pre = _f(auction.get("pre_close"))
            if pre > 0:
                open_pct = (_f(auction.get("open")) / pre - 1.0) * 100.0
        op = _f(open_pct, default=float("nan"))
        auction_amt = _f(auction.get("auction_amount") or auction.get("amount"))
        if op == op and op >= 2.0 and auction_amt > 0:
            auction_strong = True
        if op == op and op >= 3.0 and _f(auction.get("open_vol_ratio"), 1.0) < 0.5:
            auction_weak = True  # 高开但竞价量弱

    fund_accel_intra = None
    if len(minute_fund) >= 3:
        nets = [_f(r.get("main_net") or r.get("net_inflow") or r.get("super_inflow")) for r in minute_fund[-6:]]
        if len(nets) >= 3:
            fund_accel_intra = (nets[-1] - nets[0]) / 1e8

    billboard_bias = "none"
    if billboard:
        buy = sum(_f(r.get("buy_amount") or r.get("buy")) for r in billboard)
        sell = sum(_f(r.get("sell_amount") or r.get("sell")) for r in billboard)
        if buy > sell * 1.2 and buy > 0:
            billboard_bias = "in"
        elif sell > buy * 1.2 and sell > 0:
            billboard_bias = "out"

    margin_crowded = False
    if margin:
        chg = _f(margin.get("rz_change_pct") or margin.get("financing_change_pct"), default=float("nan"))
        if chg == chg and chg >= 5.0:
            margin_crowded = True

    has_any = bool(ticks or auction or minute_fund or billboard or margin)
    status = "ok" if has_any else "empty"
    gaps: list[str] = []
    if not ticks:
        gaps.append("ticks_empty")
    if not auction:
        gaps.append("auction_empty")
    if not minute_fund:
        gaps.append("minute_fund_empty")
    if not billboard:
        gaps.append("billboard_empty")
    if not margin:
        gaps.append("margin_empty")
    fetch_gaps = list(meta.get("gaps") or [])
    for g in fetch_gaps:
        if g and g not in gaps:
            gaps.append(str(g))
    elapsed_ms = meta.get("elapsed_ms")
    errors = dict(meta.get("errors") or {}) if isinstance(meta.get("errors"), dict) else {}
    attempted = list(meta.get("attempted") or [])

    evidence = [
        {"field": "sweep_buy", "value": sweep_buy},
        {"field": "dump_sell", "value": dump_sell},
        {"field": "auction_weak", "value": auction_weak},
        {"field": "auction_strong", "value": auction_strong},
        {"field": "fund_accel_intra", "value": None if fund_accel_intra is None else round(fund_accel_intra, 4)},
        {"field": "billboard_bias", "value": billboard_bias},
        {"field": "margin_crowded", "value": margin_crowded},
        {"field": "ticks_n", "value": len(ticks)},
        {"field": "minute_fund_n", "value": len(minute_fund)},
        {"field": "billboard_n", "value": len(billboard)},
    ]
    note = "微观推断≠真实盘口意图；龙虎榜 T+1 可知"
    if status == "empty":
        reason = "；".join(str(x) for x in (fetch_gaps or gaps)[:3]) or "StockDB 无分笔/竞价/龙虎/两融表"
        note = f"微观字段暂缺（{reason}）"
        if elapsed_ms is not None:
            note += f"；耗时{elapsed_ms}ms"
    return {
        "status": status,
        "enabled": True,
        "sweep_buy": sweep_buy,
        "dump_sell": dump_sell,
        "auction_weak": auction_weak,
        "auction_strong": auction_strong,
        "fund_accel_intra": None if fund_accel_intra is None else round(fund_accel_intra, 4),
        "billboard_bias": billboard_bias,
        "margin_crowded": margin_crowded,
        "evidence": evidence,
        "pit": {"billboard": "lag1", "margin": "lag0_or_lag1"},
        "gaps": gaps,
        "elapsed_ms": elapsed_ms,
        "errors": errors or None,
        "attempted": attempted or None,
        "intent_flag": INTENT_FLAG,
        "note": note,
    }


def build_behavior_trajectory(
    day_bars: list[dict[str, Any]],
    *,
    fund_rows: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    lookback: int = 20,
    min_bars: int = 12,
) -> dict[str, Any]:
    """近 N 日日线行为轨迹（价量主判 + 当日可得 B/C/D 修正）。

    分钟线不回溯（成本高且历史分钟常缺），轨迹以日线为主，标注 ``basis=1d``。
    """
    if not day_bars:
        return {
            "status": "empty",
            "points": [],
            "lookback": lookback,
            "intent_flag": INTENT_FLAG,
            "note": "无日线，无法生成轨迹",
        }
    n = len(day_bars)
    start = max(min_bars - 1, n - max(1, int(lookback)))
    funds = list(fund_rows or [])
    ctx = dict(context or {})
    points: list[dict[str, Any]] = []

    for i in range(start, n):
        window = day_bars[: i + 1]
        # 用近窗加速特征计算，保留足够长度
        feat_bars = window[-60:] if len(window) > 60 else window
        row = analyze_timeframe(feat_bars, tf="1d")
        if row.get("status") != "ok":
            continue
        primary = str(row.get("behavior") or "观望")
        conf = str(row.get("confidence") or "低")

        # 资金切到「截至当日」
        asof = str(feat_bars[-1].get("date") or "")
        asof8 = asof.replace("-", "")[:8]
        funds_cut: list[dict[str, Any]] = []
        for fr in funds:
            fd = str(fr.get("trade_date") or fr.get("date") or "").replace("-", "")[:8]
            if fd and asof8 and fd <= asof8:
                funds_cut.append(fr)
        capital = analyze_capital_flow(funds_cut[-15:], day_bars=feat_bars)
        turnover = analyze_turnover_chip(feat_bars)
        # 语境：涨停史截断到 asof；热度等静态字段保留
        zt_cut = []
        for z in list(ctx.get("zt_history") or []):
            if not isinstance(z, dict):
                continue
            zd = str(z.get("date") or "").replace("-", "")[:8]
            if not asof8 or not zd or zd <= asof8:
                zt_cut.append(z)
        day_ctx = dict(ctx)
        day_ctx["zt_history"] = zt_cut
        # 历史日不假定仍在天梯
        if asof8 and i < n - 1:
            day_ctx["on_ladder"] = False
        ctx_layer = analyze_context(feat_bars, context=day_ctx)
        primary, conf, adj = apply_layer_adjustments(
            primary, conf, capital=capital, turnover=turnover, context=ctx_layer,
        )
        points.append({
            "date": asof,
            "behavior": primary,
            "confidence": conf,
            "pv_behavior": row.get("behavior"),
            "top_score": row.get("top_score"),
            "adjustments_n": len(adj),
            "basis": "1d",
        })

    # 压缩连续相同行为，便于 UI 一行展示
    path: list[str] = []
    for p in points:
        b = str(p.get("behavior") or "观望")
        if not path or path[-1] != b:
            path.append(b)

    return {
        "status": "ok" if points else "empty",
        "points": points,
        "path": path,
        "path_text": "→".join(path) if path else "",
        "lookback": lookback,
        "n": len(points),
        "intent_flag": INTENT_FLAG,
        "note": "日线回溯轨迹；分钟共振仅体现在最新一日综合结论",
    }


def synthesize(
    timeframe_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """跨周期加权合成主结论。"""
    scores: dict[str, float] = dict.fromkeys(("加仓", "洗盘", "抢筹", "拉升", "出货"), 0.0)
    used_w = 0.0
    labels: list[str] = []
    for tf, w in TF_WEIGHTS.items():
        row = timeframe_results.get(tf) or {}
        if row.get("status") != "ok":
            continue
        beh = str(row.get("behavior") or "观望")
        if beh == "观望":
            continue
        # 用该周期 top_score 归一到 0-1 再加权
        strength = min(1.0, _f(row.get("top_score"), 40) / 80.0)
        scores[beh] = scores.get(beh, 0.0) + w * strength
        used_w += w
        labels.append(beh)

    if used_w <= 0 or not labels:
        return {
            "primary_behavior": "观望",
            "confidence": "低",
            "agreement": {
                "agree_n": 0,
                "dominant": "观望",
                "conflict_note": "有效周期不足",
                "weighted_scores": scores,
            },
        }

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    primary, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    agree_n = sum(1 for x in labels if x == primary)
    day_b = (timeframe_results.get("1d") or {}).get("behavior")
    m5_b = (timeframe_results.get("5m") or {}).get("behavior")
    conflict_note = ""
    conflict_class = ""
    conflict = False
    if day_b == "出货" and m5_b in ("抢筹", "拉升"):
        conflict = True
        conflict_class = "day_dist_intraday_bid"
        conflict_note = "日线偏出货而日内偏抢筹/拉升：倾向「反抽，中期仍偏派发」"
        primary = "出货"
    elif day_b in ("加仓", "拉升") and m5_b == "出货":
        conflict = True
        conflict_class = "day_bull_intraday_dist"
        conflict_note = "中期偏多而微观放量回落：关注短线兑现压力"
    if best - second < 0.04 and not conflict:
        primary = "观望"
        conflict_class = conflict_class or "score_tie_watch"
        conflict_note = conflict_note or "多周期分差过小，暂观望"
    conf = _confidence(agree_n, conflict, best)
    return {
        "primary_behavior": primary,
        "confidence": conf,
        "agreement": {
            "agree_n": agree_n,
            "dominant": primary,
            "conflict_note": conflict_note,
            "conflict_class": conflict_class or None,
            "weighted_scores": {k: round(v, 4) for k, v in ranked},
        },
    }


def analyze_main_force_behavior(
    code: str,
    *,
    bars_by_tf: dict[str, list[dict[str, Any]]] | None = None,
    fund_rows: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    stockdb_home: str | None = None,
    vipdoc: str | None = None,
    include_micro: bool = False,
    micro_payloads: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """分析单票多周期主力行为（V1.1 多维证据）。

    Parameters
    ----------
    bars_by_tf:
        预加载的 ``{1d,5m,15m,30m,60m}``；缺省则从本地 StockDB 读取。
    fund_rows:
        预加载资金流；缺省且服务就绪时按日K日期拉取 ``资金流``。
    context:
        可选 ``{zt_history, on_ladder, code, theme_heat, board_rank_pct,
        theme_fund_flow, theme_summary}`` 语境。
    stockdb_home:
        覆盖 ``STOCKDB_HOME``；``vipdoc`` 仅兼容旧参数名，已忽略。
    include_micro:
        True 时尽力拉取微观字段（单票懒加载；批量禁开）。
    micro_payloads:
        注入 ``{ticks, auction, minute_fund, billboard, margin}`` 跳过实盘拉取。
    """
    code6 = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]
    coverage: dict[str, Any] = {}
    data_source = "stockdb"
    preflight_info: dict[str, Any] | None = None
    _ = vipdoc
    ctx = dict(context or {})
    ctx.setdefault("code", code6)
    try:
        if bars_by_tf is None:
            from quant.data.providers.stockdb_local import load_multi_tf_bars, preflight

            preflight_info = preflight(home=stockdb_home)
            bars_by_tf = load_multi_tf_bars(code6, home=stockdb_home)
            data_source = "stockdb"
    except Exception as exc:
        logger.exception("stockdb load_multi_tf_bars failed code=%s", code6)
        hint = ""
        try:
            from quant.data.providers.stockdb_local import preflight

            preflight_info = preflight(home=stockdb_home)
            hint = str(preflight_info.get("hint") or "")
        except Exception:
            pass
        return {
            "ok": False,
            "status": "empty",
            "code": code6,
            "version": VERSION,
            "rule_version": RULE_VERSION,
            "intent_flag": INTENT_FLAG,
            "error": str(exc),
            "primary_behavior": "观望",
            "confidence": "低",
            "summary": hint or "本地 StockDB 行情不可用（请启动 stockdb.exe / 检查 STOCKDB_HOME）",
            "timeframes": {},
            "layers": {},
            "coverage": {},
            "preflight": preflight_info,
            "data_source": "stockdb",
        }

    assert bars_by_tf is not None
    tfs: dict[str, dict[str, Any]] = {}
    for tf in ("1d", "60m", "30m", "15m", "5m"):
        series = list(bars_by_tf.get(tf) or [])
        coverage[tf] = len(series)
        tfs[tf] = analyze_timeframe(series, tf=tf)

    day_bars = list(bars_by_tf.get("1d") or [])
    if fund_rows is None and day_bars:
        try:
            from quant.data.providers.stockdb_local import read_moneyflow_days

            dates = [str(b.get("date") or "") for b in day_bars[-12:]]
            fund_rows = read_moneyflow_days(code6, dates, home=stockdb_home)
        except Exception:
            logger.debug("moneyflow load failed", exc_info=True)
            fund_rows = []

    capital = analyze_capital_flow(list(fund_rows or []), day_bars=day_bars)
    turnover = analyze_turnover_chip(day_bars)
    ctx_layer = analyze_context(day_bars, context=ctx)
    trajectory = build_behavior_trajectory(
        day_bars, fund_rows=list(fund_rows or []), context=ctx, lookback=20,
    )

    micro_raw = dict(micro_payloads or {})
    if include_micro and not any(
        micro_raw.get(k) for k in ("ticks", "auction", "minute_fund", "billboard", "margin")
    ):
        try:
            from quant.data.providers.stockdb_local import try_fetch_micro_payloads

            fetched = try_fetch_micro_payloads(code6, home=stockdb_home)
            # 保留调用方预置 meta，合并拉取结果
            micro_raw = {**micro_raw, **dict(fetched or {})}
        except Exception:
            logger.debug("micro fetch failed", exc_info=True)
            micro_raw.setdefault("errors", {})
            if isinstance(micro_raw.get("errors"), dict):
                micro_raw["errors"]["fetch"] = "exception"
            micro_raw.setdefault("gaps", []).append("fetch_exception")
    fetch_meta = {
        "elapsed_ms": micro_raw.get("elapsed_ms"),
        "errors": micro_raw.get("errors"),
        "gaps": micro_raw.get("gaps"),
        "attempted": micro_raw.get("attempted"),
    }
    micro = analyze_microstructure(
        ticks=micro_raw.get("ticks"),
        auction=micro_raw.get("auction"),
        minute_fund=micro_raw.get("minute_fund"),
        billboard=micro_raw.get("billboard"),
        margin=micro_raw.get("margin"),
        enabled=bool(include_micro or micro_payloads),
        fetch_meta=fetch_meta,
    )

    chip = analyze_chip_dist()
    chip_model = analyze_chip_model(day_bars)
    # 优先 5m，其次 15m；会话代理不依赖分钟资金表
    session_flow = analyze_session_flow_proxy(
        list(bars_by_tf.get("5m") or []) or list(bars_by_tf.get("15m") or [])
    )
    try:
        from quant.analysis.chan_structure import analyze_structure

        structure = analyze_structure(day_bars, tf="1d")
    except Exception:
        logger.debug("structure layer failed", exc_info=True)
        structure = {
            "ok": False,
            "status": "empty",
            "note": "结构层计算异常",
            "intent_flag": INTENT_FLAG,
        }
    layers = {
        "price_volume": {
            "status": "ok" if any(v.get("status") == "ok" for v in tfs.values()) else "empty",
            "primary": None,
        },
        "capital_flow": capital,
        "turnover_chip": turnover,
        "context": ctx_layer,
        "trajectory": trajectory,
        "microstructure": micro,
        "chip_dist": chip,
        "chip_model": chip_model,
        "session_flow": session_flow,
        "structure": structure,
    }

    syn = synthesize(tfs)
    primary = syn["primary_behavior"]
    conf = syn["confidence"]
    conflict_note = (syn.get("agreement") or {}).get("conflict_note") or ""
    layers["price_volume"]["primary"] = primary
    primary, conf, adjustments = apply_layer_adjustments(
        primary,
        conf,
        capital=capital,
        turnover=turnover,
        context=ctx_layer,
        microstructure=micro,
        chip_model=chip_model,
        session_flow=session_flow,
        structure=structure,
    )
    ok_n = sum(1 for v in tfs.values() if v.get("status") == "ok")
    total_bars = sum(int(coverage.get(k) or 0) for k in coverage)
    if total_bars == 0:
        if preflight_info is None:
            try:
                from quant.data.providers.stockdb_local import preflight

                preflight_info = preflight(home=stockdb_home)
            except Exception:
                preflight_info = None
        hint = str((preflight_info or {}).get("hint") or "")
        summary_empty = hint or "StockDB 无可用 K 线（服务未就绪或该股尚未同步）"
        return {
            "ok": False,
            "status": "empty",
            "code": code6,
            "version": VERSION,
            "rule_version": RULE_VERSION,
            "intent_flag": INTENT_FLAG,
            "error": "stockdb_no_bars" if (preflight_info or {}).get("ok") else "stockdb_not_ready",
            "primary_behavior": "观望",
            "confidence": "低",
            "summary": summary_empty,
            "timeframes": tfs,
            "layers": layers,
            "trajectory": trajectory,
            "adjustments": adjustments,
            "agreement": syn.get("agreement"),
            "coverage": {
                **coverage,
                "note": hint or "等待 stockdb.exe 监听 7899 并完成数据同步",
            },
            "preflight": preflight_info,
            "data_source": data_source,
            "disclaimer": "价量/资金行为推断≠真实主力意图，≠买卖建议；数据源为本地 StockDB",
        }

    status = "ok" if ok_n >= 2 else ("partial" if ok_n == 1 else "empty")
    note = ""
    if coverage.get("5m", 0) == 0 and coverage.get("15m", 0) == 0:
        note = "无 StockDB 分钟线，仅日线可判；请确认分钟数据已同步"
    elif coverage.get("1d", 0) == 0:
        note = "无日线，仅分钟线可判"
    if capital.get("status") != "ok":
        note = (note + "；" if note else "") + "资金流层暂缺，结论偏价量"
    if micro.get("status") == "skipped":
        note = (note + "；" if note else "") + "微观层未加载"
    elif micro.get("status") == "empty" and include_micro:
        note = (note + "；" if note else "") + "微观字段暂缺"
    if chip_model.get("status") == "ok":
        note = (note + "；" if note else "") + f"CYQ阶段{chip_model.get('phase')}"
    elif chip_model.get("status") == "empty":
        note = (note + "；" if note else "") + "chip_model暂缺"
    if session_flow.get("status") == "ok":
        note = (note + "；" if note else "") + "会话资金代理L1"
    elif session_flow.get("status") == "empty":
        note = (note + "；" if note else "") + "会话代理不可用"
    if structure.get("status") in ("ok", "partial") and structure.get("summary"):
        note = (note + "；" if note else "") + "结构:" + str(structure.get("summary"))
    elif structure.get("status") in ("empty", "insufficient"):
        note = (note + "；" if note else "") + "结构层暂缺"

    summary = _summary_text(primary, conf, tfs, conflict_note)
    if adjustments:
        summary += "；修正 " + "、".join(
            str(a.get("note") or a.get("rule")) for a in adjustments[:3]
        )
    if trajectory.get("path_text"):
        summary += "；轨迹 " + str(trajectory["path_text"])

    return {
        "ok": status != "empty",
        "status": status,
        "code": code6,
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "intent_flag": INTENT_FLAG,
        "data_source": data_source,
        "primary_behavior": primary,
        "confidence": conf,
        "summary": summary,
        "timeframes": tfs,
        "layers": layers,
        "trajectory": trajectory,
        "adjustments": adjustments,
        "agreement": syn.get("agreement"),
        "coverage": {**coverage, "note": note},
        "preflight": preflight_info,
        "disclaimer": "价量/资金行为推断≠真实主力意图，≠买卖建议；数据源为本地 StockDB",
    }


__all__ = [
    "BEHAVIORS",
    "INTENT_FLAG",
    "RULE_VERSION",
    "VERSION",
    "analyze_capital_flow",
    "analyze_chip_dist",
    "analyze_chip_model",
    "analyze_context",
    "analyze_main_force_behavior",
    "analyze_microstructure",
    "analyze_session_flow_proxy",
    "analyze_timeframe",
    "analyze_turnover_chip",
    "apply_layer_adjustments",
    "build_behavior_trajectory",
    "synthesize",
]
