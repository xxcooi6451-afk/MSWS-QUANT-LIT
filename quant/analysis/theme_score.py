"""题材五维评分卡（程序算分，可复现）。

维与默认权重（limit-up-dao 思想，权重可本地化）：
  msg        消息/催化  0.15
  fund       资金       0.20
  seal       封板质量   0.25
  resonance  板块共振   0.25
  board      板位结构   0.15

实盘口径（与 UI「热度」列对应）：
  - 分数是 0–99 的相对强弱，不是胜率。
  - 宽概念（成员过多）压共振分，避免「大杂烩」虚高。
  - 封板/资金/厚度均用边际递减曲线，抑制超宽题材靠堆家数碾压龙头梯队。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "msg": 0.15,
    "fund": 0.20,
    "seal": 0.25,
    "resonance": 0.25,
    "board": 0.15,
    # path 默认 0：须 S2 门禁 PASS 后才可调高（见 theme_path_vote_eval）
    "path": 0.0,
}

DIM_LABELS = {
    "msg": "消息",
    "fund": "资金",
    "seal": "封板",
    "resonance": "共振",
    "board": "板位",
    "path": "路径",
}


def load_weights(path: str | None = None) -> dict[str, float]:
    """读权重文件；非法或缺省时回落 DEFAULT_WEIGHTS 并归一。"""
    weights = dict(DEFAULT_WEIGHTS)
    weight_path = Path(path) if path else None
    if weight_path is not None and weight_path.is_file():
        try:
            with weight_path.open(encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for k in DEFAULT_WEIGHTS:
                    if k in raw:
                        weights[k] = float(raw[k])
        except Exception:
            pass
    total = sum(max(0.0, float(v)) for v in weights.values()) or 1.0
    return {k: max(0.0, float(weights[k])) / total for k in DEFAULT_WEIGHTS}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _sat(x: float, *, scale: float, cap: float) -> float:
    """log1p 饱和：家数/金额越大边际越小，抑制虚胖题材。"""
    x = max(0.0, float(x))
    scale = max(1e-9, float(scale))
    return min(float(cap), float(cap) * math.log1p(x) / math.log1p(scale))


def dim_msg(*, reason_hit_ratio: float, keyword_hits: int = 0) -> float:
    """消息/催化：原因覆盖率 + 关键词命中加成。"""
    base = _clamp(float(reason_hit_ratio) * 100.0)
    bonus = min(20.0, max(0, int(keyword_hits)) * 5.0)
    return _clamp(base * 0.75 + bonus + (10.0 if reason_hit_ratio > 0 else 0.0))


def dim_fund(*, net_inflow: float, pct: float = 0.0) -> float:
    """资金：净流入为主（对数饱和），涨幅为辅；流出降权。"""
    yi = float(net_inflow or 0.0) / 1e8
    if yi >= 0:
        # ~8 亿附近接近高分；再堆金额边际很小
        flow = _sat(yi, scale=8.0, cap=78.0)
    else:
        flow = _sat(abs(yi), scale=10.0, cap=38.0) * 0.35
    mom = _clamp(max(-10.0, float(pct or 0.0)) * 4.0, 0.0, 22.0)
    return _clamp(flow + mom)


def dim_seal(
    *,
    seal: int,
    break_count: float = 0.0,
    first_zt_score: float = 50.0,
) -> float:
    """封板质量：封板家数（饱和）高、炸板少、首封越早越好。"""
    # 约 12 家封板接近封板维高位，避免 50+ 家概念碾压
    seal_s = _sat(max(0, int(seal)), scale=12.0, cap=52.0)
    break_pen = min(32.0, max(0.0, float(break_count)) * 7.5)
    first = _clamp(float(first_zt_score), 0.0, 28.0)
    return _clamp(seal_s + first - break_pen + 14.0)


def dim_resonance(
    *,
    overlap_count: int,
    zt_total: int,
    theme_zt_count: int = 0,
    member_count: int = 0,
) -> float:
    """共振：涨停重合宽度 + 同题材涨停数；过宽题材惩罚。"""
    zt_total = max(1, int(zt_total or 1))
    ov = max(0, int(overlap_count or 0))
    # 重合家数饱和，避免宽概念靠 overlap 绝对值虚高
    breadth = (ov / zt_total) * 100.0
    same_raw = max(0, int(theme_zt_count or overlap_count or 0))
    same = _sat(same_raw, scale=10.0, cap=38.0)
    s = breadth * 0.50 + same
    mc = int(member_count or 0)
    if mc > 600:
        s -= 18
    elif mc > 350:
        s -= 10
    elif mc > 200:
        s -= 4
    return _clamp(s)


def dim_board(
    *,
    max_lbts: int,
    height: int = 0,
    total_height: int = 0,
    promote_rate: float = 0.0,
) -> float:
    """板位：龙头高度为主，梯队厚度（total_height）为辅 + 晋级率。

    height / max_lbts：题材内最高连板（龙头高度）。
    total_height：梯队厚度（成分连板数之和），宽概念用 log 饱和。
    """
    peak = max(int(max_lbts or 0), int(height or 0))
    # 3 板附近高贡献，5 板以上边际递减（高位分歧常见）
    peak_s = _sat(peak, scale=3.0, cap=50.0) if peak > 0 else 0.0
    # 厚度：强调「有中军」，不奖励无限堆首板
    depth_s = _sat(max(0, int(total_height or 0)), scale=18.0, cap=26.0)
    promo = _clamp(float(promote_rate or 0.0) * 0.32, 0.0, 30.0)
    return _clamp(peak_s + depth_s + promo + 8.0)


def dim_path(
    *,
    path_votes: float = 0.0,
    path_avg_sim: float = 0.0,
    path_n: int = 0,
) -> float:
    """路径共振：票数 + 均相似 + 归属只数（权重默认 0，门禁未过不参与总分）。"""
    votes = min(55.0, max(0.0, float(path_votes or 0.0)) * 8.0)
    sim = _clamp(float(path_avg_sim or 0.0) * 35.0, 0.0, 35.0)
    n = min(20.0, max(0, int(path_n or 0)) * 4.0)
    return _clamp(votes + sim + n)


def score_theme_5d(
    *,
    overlap_count: int,
    zt_total: int,
    seal: int,
    height: int,
    total_height: int,
    pct: float,
    net_inflow: float,
    member_count: int,
    max_lbts: int = 0,
    promote_rate: float = 0.0,
    break_count: float = 0.0,
    reason_hit_ratio: float = 0.0,
    theme_zt_count: int = 0,
    keyword_hits: int = 0,
    first_zt_score: float = 50.0,
    path_votes: float = 0.0,
    path_avg_sim: float = 0.0,
    path_n: int = 0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """返回 dims(0-100) + score(0-99) + dominant 主因维。

    ``path`` 维默认权重 0；仅当权重>0 时写入 dims（避免 UI 误显）。
    """
    w = weights or DEFAULT_WEIGHTS
    dims = {
        "msg": round(dim_msg(
            reason_hit_ratio=reason_hit_ratio, keyword_hits=keyword_hits
        ), 1),
        "fund": round(dim_fund(net_inflow=net_inflow, pct=pct), 1),
        "seal": round(dim_seal(
            seal=seal, break_count=break_count, first_zt_score=first_zt_score
        ), 1),
        "resonance": round(dim_resonance(
            overlap_count=overlap_count,
            zt_total=zt_total,
            theme_zt_count=theme_zt_count,
            member_count=member_count,
        ), 1),
        "board": round(dim_board(
            max_lbts=max_lbts or height,
            height=height,
            total_height=total_height,
            promote_rate=promote_rate,
        ), 1),
    }
    if float(w.get("path", 0) or 0) > 0:
        dims["path"] = round(dim_path(
            path_votes=path_votes, path_avg_sim=path_avg_sim, path_n=path_n
        ), 1)
    total_w = sum(float(w.get(k, 0)) for k in dims) or 1.0
    weighted = sum(dims[k] * float(w.get(k, 0)) for k in dims) / total_w
    # 映射到 0-99，略抬中枢便于与旧分可比
    score = int(max(0, min(99, round(weighted * 0.92 + 4))))
    # dominant 忽略权重为 0 的维
    scored_dims = {k: v for k, v in dims.items() if float(w.get(k, 0) or 0) > 0} or dims
    dominant = max(scored_dims.items(), key=lambda kv: kv[1])[0]
    return {
        "dims": dims,
        "score": score,
        "dominant": dominant,
        "dominant_label": DIM_LABELS.get(dominant, dominant),
        "weights": {k: round(float(w.get(k, 0)), 4) for k in dims},
    }
