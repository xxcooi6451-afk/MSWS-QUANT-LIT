"""V2 三级评分（P1）。

- daily_heat_score：当日活跃强度
- persistence_score：持续获得关注
- structure_quality_score：内部结构健康度

四维热度权重为设计初值，未宣称最优。缺资金时不记 0，降置信度。
"""
from __future__ import annotations

import math
from typing import Any

from quant.analysis.theme_score import (
    dim_board,
    dim_fund,
    dim_resonance,
    dim_seal,
)

# 设计初值（方案 5.2）；加载时可覆盖
HEAT_WEIGHTS = {
    "attention": 0.20,  # 市场关注度
    "fund": 0.25,       # 资金参与度
    "price": 0.30,      # 价格行为强度
    "diffusion": 0.25,  # 持续与扩散（当日截面代理）
}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _sat(x: float, *, scale: float, cap: float) -> float:
    x = max(0.0, float(x))
    scale = max(1e-9, float(scale))
    return min(float(cap), float(cap) * math.log1p(x) / math.log1p(scale))


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        x = float(v)
    except (TypeError, ValueError):
        return default
    else:
        return None if x != x else x


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def dim_attention(*, zt_count: int, active_members: int = 0, reason_hit_ratio: float = 0.0) -> float:
    zt = _sat(max(0, zt_count), scale=8.0, cap=55.0)
    mem = _sat(max(0, active_members), scale=15.0, cap=25.0)
    msg = _clamp(float(reason_hit_ratio or 0.0) * 20.0, 0.0, 20.0)
    return _clamp(zt + mem + msg)


def dim_diffusion_cross_section(
    *,
    zt_count: int,
    max_lbts: int,
    promote_rate: float = 0.0,
    new_members: int = 0,
) -> float:
    breadth = _sat(max(0, zt_count), scale=10.0, cap=40.0)
    height = _sat(max(0, max_lbts), scale=3.0, cap=30.0)
    promo = _clamp(float(promote_rate or 0.0) * 25.0, 0.0, 20.0)
    neu = _sat(max(0, new_members), scale=5.0, cap=10.0)
    return _clamp(breadth + height + promo + neu)


def _heat_weights(weights: dict[str, float] | None) -> dict[str, float]:
    w = dict(HEAT_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    total = sum(max(0.0, value) for value in w.values()) or 1.0
    return {key: max(0.0, value) / total for key, value in w.items()}


def _fund_dimension(
    *, fund_missing: bool, net_inflow: float | None, pct: float | None
) -> tuple[float | None, float, str]:
    if fund_missing or net_inflow is None:
        return None, 50.0, "资金证据缺失：资金维用中性占位并降置信度"
    score = dim_fund(net_inflow=float(net_inflow), pct=float(pct or 0.0))
    return score, score, ""


def _price_dimension(
    *,
    seal: int,
    zt_count: int,
    max_lbts: int,
    total_height: int,
    promote_rate: float,
    break_count: float,
    pct: float | None,
) -> float:
    price = _clamp(
        0.45 * dim_seal(seal=seal or zt_count, break_count=break_count)
        + 0.55 * dim_board(
            max_lbts=max_lbts,
            height=max_lbts,
            total_height=total_height,
            promote_rate=promote_rate,
        )
    )
    if pct is not None:
        price = _clamp(price * 0.85 + _clamp(max(-5.0, float(pct)) * 3.0, 0.0, 25.0))
    return price


def _diffusion_dimension(
    *,
    zt_count: int,
    max_lbts: int,
    promote_rate: float,
    overlap_count: int,
    zt_total: int,
    member_count: int,
) -> float:
    diffusion = dim_diffusion_cross_section(
        zt_count=zt_count,
        max_lbts=max_lbts,
        promote_rate=promote_rate,
    )
    resonance = dim_resonance(
        overlap_count=overlap_count or zt_count,
        zt_total=max(1, zt_total),
        theme_zt_count=zt_count,
        member_count=member_count,
    )
    return _clamp(0.7 * diffusion + 0.3 * resonance)


def score_daily_heat(
    *,
    zt_count: int = 0,
    seal: int = 0,
    max_lbts: int = 0,
    total_height: int = 0,
    pct: float | None = None,
    net_inflow: float | None = None,
    fund_missing: bool = False,
    overlap_count: int = 0,
    zt_total: int = 1,
    member_count: int = 0,
    promote_rate: float = 0.0,
    break_count: float = 0.0,
    reason_hit_ratio: float = 0.0,
    active_members: int = 0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    w = _heat_weights(weights)

    attention = dim_attention(
        zt_count=zt_count,
        active_members=active_members or zt_count,
        reason_hit_ratio=reason_hit_ratio,
    )
    fund, fund_score, fund_note = _fund_dimension(
        fund_missing=fund_missing, net_inflow=net_inflow, pct=pct
    )
    price = _price_dimension(
        seal=seal,
        zt_count=zt_count,
        max_lbts=max_lbts,
        total_height=total_height,
        promote_rate=promote_rate,
        break_count=break_count,
        pct=pct,
    )
    diffusion = _diffusion_dimension(
        zt_count=zt_count,
        max_lbts=max_lbts,
        promote_rate=promote_rate,
        overlap_count=overlap_count,
        zt_total=zt_total,
        member_count=member_count,
    )

    dims = {
        "attention": round(attention, 1),
        "fund": None if fund is None else round(fund, 1),
        "price": round(price, 1),
        "diffusion": round(diffusion, 1),
    }
    score = (
        w["attention"] * attention
        + w["fund"] * fund_score
        + w["price"] * price
        + w["diffusion"] * diffusion
    )
    score = _clamp(score) * 0.99  # 0–99
    conf = 0.75
    if fund_missing or net_inflow is None:
        conf = 0.5
    return {
        "daily_heat_score": round(score, 1),
        "dims": dims,
        "weights": w,
        "confidence": conf,
        "fund_missing": bool(fund_missing or net_inflow is None),
        "note": fund_note or "四维当日热度（设计初值权重）",
        "score_version": "heat-4d-p1-2026.12",
    }


def score_persistence(
    *,
    active_days_5: int = 0,
    active_days_10: int = 0,
    active_days_20: int = 0,
    continuous_active_days: int = 0,
    streak: int = 0,
    max_streak: int = 0,
    rank_now: int | None = None,
    rank_prev: int | None = None,
) -> dict[str, Any]:
    """持续强度：活跃天数 + 连续度 + 排名改善。"""
    a5 = _clamp(_i(active_days_5) / 5.0 * 100.0)
    a10 = _clamp(_i(active_days_10) / 10.0 * 100.0)
    a20 = _clamp(_i(active_days_20) / 20.0 * 100.0)
    cont = _clamp(max(_i(continuous_active_days), _i(streak)) / 8.0 * 100.0)
    peak = _clamp(_i(max_streak) / 10.0 * 100.0)
    rank_delta = 50.0
    if rank_now is not None and rank_prev is not None:
        # 名次越小越好；改善为正
        delta = int(rank_prev) - int(rank_now)
        rank_delta = _clamp(50.0 + delta * 8.0)
    score = 0.25 * a5 + 0.20 * a10 + 0.15 * a20 + 0.25 * cont + 0.10 * peak + 0.05 * rank_delta
    return {
        "persistence_score": round(_clamp(score) * 0.99, 1),
        "components": {
            "active_days_5": a5,
            "active_days_10": a10,
            "active_days_20": a20,
            "continuous": cont,
            "max_streak": peak,
            "rank_delta": rank_delta,
        },
        "confidence": 0.7,
        "score_version": "persistence-p1-2026.12",
    }


def score_structure_quality(
    *,
    max_lbts: int = 0,
    zt_count: int = 0,
    has_leader: bool = False,
    has_core: bool = False,
    follower_n: int = 0,
    break_rate: float | None = None,
    promote_rate: float | None = None,
    leader_turnover_ok: bool = False,
) -> dict[str, Any]:
    """结构质量：龙头辨识 + 中军 + 梯队 + 炸板/晋级。"""
    leader = 70.0 if has_leader else (40.0 if max_lbts >= 2 else 20.0)
    if max_lbts >= 3:
        leader = max(leader, 80.0)
    core = 65.0 if has_core else 35.0
    ladder = _sat(max(0, zt_count), scale=6.0, cap=40.0) + _sat(
        max(0, follower_n), scale=8.0, cap=20.0
    )
    quality = 50.0
    if promote_rate is not None:
        quality += _clamp(float(promote_rate) * 40.0, 0.0, 25.0) - 10.0
    if break_rate is not None:
        quality -= _clamp(float(break_rate) * 50.0, 0.0, 30.0)
    if leader_turnover_ok:
        quality += 8.0
    score = 0.35 * leader + 0.25 * core + 0.25 * _clamp(ladder) + 0.15 * _clamp(quality)
    return {
        "structure_quality_score": round(_clamp(score) * 0.99, 1),
        "components": {
            "leader": leader,
            "core": core,
            "ladder": _clamp(ladder),
            "quality_adj": _clamp(quality),
        },
        "confidence": 0.65,
        "score_version": "structure-p1-2026.12",
    }


def _structure_from_theme(theme, zt, max_lbts):
    struct = theme.get("structure") or {}
    roles = struct.get("roles") if isinstance(struct, dict) else {}
    has_leader = bool(
        (roles or {}).get("leader") or theme.get("has_leader") or max_lbts >= 2
    )
    has_core = bool((roles or {}).get("core") or theme.get("has_core"))
    follower_n = _i(
        (roles or {}).get("follower_n") or theme.get("follower_n") or max(0, zt - 1)
    )
    return score_structure_quality(
        max_lbts=max_lbts,
        zt_count=zt,
        has_leader=has_leader,
        has_core=has_core,
        follower_n=follower_n,
        break_rate=_f(theme.get("break_rate")),
        promote_rate=_f(theme.get("promote_rate")),
    )


def _triple_heat(
    theme: dict[str, Any], zt: int, max_lbts: int, seal: int
) -> dict[str, Any]:
    fund_missing = theme.get("fund_missing")
    net = _f(theme.get("net_inflow"))
    if fund_missing is None and net is None and theme.get("fund_ready") is False:
        fund_missing = True
    return score_daily_heat(
        zt_count=zt,
        seal=seal,
        max_lbts=max_lbts,
        total_height=_i(theme.get("total_height")),
        pct=_f(theme.get("pct")),
        net_inflow=net,
        fund_missing=bool(fund_missing),
        overlap_count=_i(theme.get("overlap_count") or zt),
        zt_total=max(1, _i(theme.get("zt_total") or theme.get("market_zt") or 1)),
        member_count=_i(theme.get("member_count")),
        promote_rate=float(_f(theme.get("promote_rate"), 0.0) or 0.0),
        break_count=float(_f(theme.get("break_count"), 0.0) or 0.0),
        reason_hit_ratio=float(_f(theme.get("reason_hit_ratio"), 0.0) or 0.0),
    )


def _triple_persistence(theme: dict[str, Any]) -> dict[str, Any]:
    return score_persistence(
        active_days_5=_i(theme.get("active_days_5")),
        active_days_10=_i(theme.get("active_days_10")),
        active_days_20=_i(theme.get("active_days_20")),
        continuous_active_days=_i(theme.get("continuous_active_days") or theme.get("streak")),
        streak=_i(theme.get("streak")),
        max_streak=_i(theme.get("max_streak")),
        rank_now=theme.get("rank"),
        rank_prev=theme.get("rank_prev"),
    )


def score_theme_triple(theme: dict[str, Any]) -> dict[str, Any]:
    """从 Legacy theme 行提取字段 → 三级分。"""
    zt = _i(theme.get("zt_count") or theme.get("theme_zt_count") or theme.get("overlap_count"))
    max_lbts = _i(theme.get("max_lbts") or theme.get("lbts") or theme.get("height"))
    seal = _i(theme.get("seal") or zt)
    heat = _triple_heat(theme, zt, max_lbts, seal)
    persist = _triple_persistence(theme)
    structure = _structure_from_theme(theme, zt, max_lbts)
    return {
        "theme_id": theme.get("theme_id"),
        "theme_name": theme.get("theme_name") or theme.get("label"),
        "asof": theme.get("asof"),
        "daily_heat_score": heat["daily_heat_score"],
        "persistence_score": persist["persistence_score"],
        "structure_quality_score": structure["structure_quality_score"],
        "heat": heat,
        "persistence": persist,
        "structure_quality": structure,
        "confidence": round(
            min(heat["confidence"], persist["confidence"], structure["confidence"]),
            3,
        ),
        "score_version": "triple-p1-2026.12",
    }
