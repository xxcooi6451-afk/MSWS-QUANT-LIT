"""题材近 N 日轮动：连续 / 回流 / 退潮 / 新晋。

输入为按日的题材日榜（label → zt_count / rank），纯本地零网络。
标签语义对齐 vibe-astock 口径，阈值可本地化。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

# 标签常量（API / UI 共用）
TAG_CONTINUOUS = "连续"  # 近窗内持续出现且含当日
TAG_RETURN = "回流"  # 曾出现 → 缺席 → 当日再现
TAG_FADE = "退潮"  # 曾热、当日弱化或消失
TAG_NEW = "新晋"  # 窗口内首次出现在当日
TAG_FLAT = "平淡"  # 有历史但不够成上述四类（极少）


def label_rotation(
    present_hist: list[bool],
    *,
    rank_hist: list[int | None] | None = None,
    fade_rank_threshold: int = 15,
) -> str:
    """根据「是否上榜」与可选排名序列打轮动标签。

    present_hist / rank_hist：时间从旧到新，最后一格为 asof 日。
    rank 越小越热；None 表示当日无排名。
    """
    _ = rank_hist, fade_rank_threshold  # 保留公开参数；排名退潮由 build_rotation 处理。
    if not present_hist:
        return TAG_FLAT
    n = len(present_hist)
    today = bool(present_hist[-1])
    earlier = present_hist[:-1]

    if today:
        if not any(earlier):
            return TAG_NEW
        # 回流：中间有断层，且更早曾出现
        if False in earlier and True in earlier:
            # 找最后一次 True 是否与 today 不相邻
            last_true = max(i for i, v in enumerate(earlier) if v)
            if last_true < n - 2:  # 与今日之间至少隔一天
                return TAG_RETURN
        # 连续：含今日，且最近一段连续 True（至少 2 天）
        streak = 0
        for v in reversed(present_hist):
            if not v:
                break
            streak += 1
        if streak >= 2:
            return TAG_CONTINUOUS
        # 今日有、昨日无、更早也无 → 已由 NEW 覆盖；更早有但昨日无 → RETURN
        return TAG_NEW if not any(earlier) else TAG_RETURN

    # 今日未上榜
    if any(earlier):
        return TAG_FADE
    return TAG_FLAT


def _rank_map(day_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """day_items: [{label, zt_count, ...}] 已按热度降序 → label 索引。"""
    out: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(day_items):
        lab = str(it.get("label") or it.get("name") or "").strip()
        if not lab:
            continue
        out[lab] = {
            "label": lab,
            "rank": i + 1,
            "zt_count": int(it.get("zt_count") or it.get("count") or 0),
            "max_lbts": int(it.get("max_lbts") or 0),
            "avg_turnover": float(it.get("avg_turnover") or 0),
            "sum_amount_wan": float(it.get("sum_amount_wan") or 0),
            "hsl_board_n": int(it.get("hsl_board_n") or 0),
        }
    return out


def build_rotation(
    daily_boards: list[dict[str, Any]],
    *,
    top_n_track: int = 30,
    fade_rank_threshold: int = 15,
) -> dict[str, Any]:
    """构建近 N 日题材轮动面板。

    Parameters
    ----------
    daily_boards:
        旧→新 列表，每项::
          {date: 'YYYY-MM-DD', items: [{label, zt_count, max_lbts}], missing?: bool}
        missing=True 表示该日无数据（不计入 present，记入 missing_dates）。
    """
    dates: list[str] = []
    missing_dates: list[str] = []
    day_maps: list[dict[str, dict[str, Any]]] = []

    for day in daily_boards:
        d = str(day.get("date") or "")[:10]
        dates.append(d)
        if day.get("missing"):
            missing_dates.append(d)
            day_maps.append({})
            continue
        items = list(day.get("items") or [])[: max(1, int(top_n_track))]
        day_maps.append(_rank_map(items))

    # 全窗口出现过的题材
    all_labels: set[str] = set()
    for m in day_maps:
        all_labels.update(m.keys())

    themes: list[dict[str, Any]] = []
    for lab in sorted(all_labels):
        present_hist: list[bool] = []
        rank_hist: list[int | None] = []
        zt_count_hist: list[int | None] = []
        turnover_hist: list[float | None] = []
        for i, m in enumerate(day_maps):
            # 缺日记录到 missing_dates，标签序列用 False 表示未观测到上榜；
            # 缺日本身不作为退潮的唯一依据。
            if dates[i] in missing_dates:
                present_hist.append(False)
                rank_hist.append(None)
                zt_count_hist.append(None)
                turnover_hist.append(None)
                continue
            hit = m.get(lab)
            if hit:
                present_hist.append(True)
                rank_hist.append(int(hit["rank"]))
                zt_count_hist.append(int(hit["zt_count"]))
                turnover_hist.append(float(hit.get("avg_turnover") or 0))
            else:
                present_hist.append(False)
                rank_hist.append(None)
                zt_count_hist.append(0)
                turnover_hist.append(0.0)

        tag = label_rotation(
            present_hist,
            rank_hist=rank_hist,
            fade_rank_threshold=fade_rank_threshold,
        )
        # 当日弱化：仍上榜但排名掉出阈值 → 也标退潮
        if (
            present_hist[-1]
            and rank_hist[-1] is not None
            and rank_hist[-1] > fade_rank_threshold
            and any(r is not None and r <= fade_rank_threshold for r in rank_hist[:-1])
        ):
            tag = TAG_FADE

        today = day_maps[-1].get(lab) if day_maps else None
        turn_vals = [
            float(v)
            for v, on in zip(turnover_hist, present_hist, strict=False)
            if on and v
        ]
        themes.append(
            {
                "label": lab,
                "tag": tag,
                "rank_hist": rank_hist,
                "zt_count_hist": zt_count_hist,
                "turnover_hist": turnover_hist,
                "present_hist": present_hist,
                "rank": today["rank"] if today else None,
                "zt_count": today["zt_count"] if today else 0,
                "max_lbts": today["max_lbts"] if today else 0,
                "avg_turnover": float(today.get("avg_turnover") or 0) if today else 0.0,
                "mean_turnover": round(sum(turn_vals) / len(turn_vals), 4)
                if turn_vals
                else 0.0,
                "hsl_board_n": int(today.get("hsl_board_n") or 0) if today else 0,
                "streak": _streak(present_hist),
                "max_streak": max_streak(present_hist),
                "days_in_top": sum(1 for v in present_hist if v),
            }
        )

    # 排序：当日有排名的优先，再按 tag 权重、zt_count
    tag_w = {
        TAG_CONTINUOUS: 0,
        TAG_NEW: 1,
        TAG_RETURN: 2,
        TAG_FADE: 3,
        TAG_FLAT: 4,
    }
    themes.sort(
        key=lambda t: (
            0 if t["rank"] is not None else 1,
            t["rank"] if t["rank"] is not None else 999,
            tag_w.get(t["tag"], 9),
            -int(t["zt_count"] or 0),
            t["label"],
        )
    )

    asof = dates[-1] if dates else ""
    stage = build_rotation_stage(daily_boards, top_k=min(10, int(top_n_track or 10)))
    return {
        "ok": True,
        "asof": asof,
        "n": len(dates),
        "dates": dates,
        "missing_dates": missing_dates,
        "degraded": bool(missing_dates) or len(dates) < 2,
        "theme_count": len(themes),
        "themes": themes,
        "tag_summary": _tag_summary(themes),
        "rotation_stage": stage,
    }


def _day_item_index(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """label → {rank, zt_count, max_lbts, avg_turnover}（按输入顺序定名次）。"""
    out: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(items or []):
        lab = str(it.get("label") or it.get("name") or "").strip()
        if not lab or lab in out:
            continue
        out[lab] = {
            "label": lab,
            "rank": i + 1,
            "zt_count": int(it.get("zt_count") or it.get("count") or 0),
            "max_lbts": int(it.get("max_lbts") or it.get("height") or 0),
            "avg_turnover": float(it.get("avg_turnover") or 0),
        }
    return out


def _handoff_height_score(
    *,
    rank: int | None,
    max_lbts: int = 0,
    zt_count: int = 0,
) -> float:
    """交接「高度」综合分 0–100：名次越前、连板越高、宽度越大越强。

    实盘口径：名次是席位高度，max_lbts 是龙头连板高度，zt_count 是梯队宽度。
    """
    if rank is None and max_lbts <= 0 and zt_count <= 0:
        return 0.0
    # 名次：#1→100，#10→10，未上榜→0
    rank_s = max(0.0, 110.0 - 10.0 * float(rank)) if rank is not None else 0.0
    peak_s = min(40.0, max(0, int(max_lbts)) * 10.0)
    width_s = min(25.0, max(0, int(zt_count)) * 2.5)
    return round(min(100.0, 0.55 * rank_s + peak_s + width_s), 1)


def _sort_carry(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """承接：今名次优先 → 名次改善 → 连板高度 → 涨停宽度。"""
    return sorted(
        rows,
        key=lambda r: (
            int(r.get("rank_now") or 999),
            -int(r.get("rank_delta") or 0),  # prev-now，正=上升
            -int(r.get("max_lbts") or 0),
            -int(r.get("zt_count") or 0),
            str(r.get("label") or ""),
        ),
    )


def _sort_intrude(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """新进：抢戏强度 = 今名次优先 → 连板高度 → 宽度。"""
    return sorted(
        rows,
        key=lambda r: (
            int(r.get("rank_now") or 999),
            -int(r.get("max_lbts") or 0),
            -int(r.get("zt_count") or 0),
            str(r.get("label") or ""),
        ),
    )


def _sort_drop(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """掉出：越是昨日高位/高板掉出越重要。"""
    return sorted(
        rows,
        key=lambda r: (
            int(r.get("rank_prev") or 999),
            -int(r.get("max_lbts") or 0),
            -int(r.get("zt_count") or 0),
            str(r.get("label") or ""),
        ),
    )


def _build_handoff_row(
    label: str,
    *,
    role: str,
    now: dict[str, Any] | None,
    prev: dict[str, Any] | None,
) -> dict[str, Any]:
    rank_now = int(now["rank"]) if now and now.get("rank") is not None else None
    rank_prev = int(prev["rank"]) if prev and prev.get("rank") is not None else None
    # 高度取有值一侧：承接/新进看今日，掉出看昨日
    src = now or prev or {}
    max_lbts = int(src.get("max_lbts") or 0)
    zt_count = int(src.get("zt_count") or 0)
    rank_for_h = rank_now if role != "drop" else rank_prev
    height_score = _handoff_height_score(
        rank=rank_for_h, max_lbts=max_lbts, zt_count=zt_count,
    )
    delta = None
    if rank_now is not None and rank_prev is not None:
        delta = int(rank_prev) - int(rank_now)
    return {
        "label": label,
        "role": role,
        "rank_now": rank_now,
        "rank_prev": rank_prev,
        "rank_delta": delta,
        "max_lbts": max_lbts,
        "height": max_lbts,  # UI 别名：连板高度
        "zt_count": zt_count,
        "height_score": height_score,
    }


def build_rotation_stage(
    daily_boards: list[dict[str, Any]],
    *,
    top_k: int = 10,
    handoff_n: int = 3,
) -> dict[str, Any]:
    """近 N 日 TopK 题材交接：日切进/出/留守 + asof 接力摘要。

    成员口径（锁死）：
      承接/stay = 今日 TopK ∩ 昨日 TopK
      新进/enter = 今日 TopK − 昨日 TopK
      掉出/exit = 昨日 TopK − 今日 TopK

    高度口径（展示/排序，不改成员）：
      height/max_lbts = 该题材日榜龙头连板
      height_score = 名次席位 × 连板高度 × 涨停宽度 的综合分
      卡内排序：承接看今名次+升位，新进看抢戏强度，掉出看昨日高位掉出

    输入同 build_rotation 的 daily_boards（旧→新）。
    """
    top_k = max(3, min(30, int(top_k or 10)))
    handoff_n = max(1, min(10, int(handoff_n or 3)))
    days_out: list[dict[str, Any]] = []
    prev_labels: list[str] = []
    prev_set: set[str] = set()
    prev_index: dict[str, dict[str, Any]] = {}

    for day in daily_boards or []:
        d = str(day.get("date") or "")[:10]
        missing = bool(day.get("missing"))
        items = list(day.get("items") or [])[:top_k] if not missing else []
        index = _day_item_index(items) if not missing else {}
        labels = list(index.keys())
        cur_set = set(labels)
        if missing:
            enter, exit_, stay = [], [], []
        elif not prev_labels:
            enter, exit_, stay = list(labels), [], []
        else:
            enter = [x for x in labels if x not in prev_set]
            exit_ = [x for x in prev_labels if x not in cur_set]
            stay = [x for x in labels if x in prev_set]

        cells = []
        for i, lab in enumerate(labels):
            meta = index.get(lab) or {}
            if not prev_labels:
                mark = "新"
            elif lab in prev_set:
                mark = "="
            else:
                mark = "↑"
            cells.append({
                "rank": i + 1,
                "label": lab,
                "mark": mark,
                "max_lbts": int(meta.get("max_lbts") or 0),
                "zt_count": int(meta.get("zt_count") or 0),
                "height_score": _handoff_height_score(
                    rank=i + 1,
                    max_lbts=int(meta.get("max_lbts") or 0),
                    zt_count=int(meta.get("zt_count") or 0),
                ),
            })
        for lab in exit_:
            meta = prev_index.get(lab) or {}
            cells.append({
                "rank": None,
                "label": lab,
                "mark": "↓",
                "max_lbts": int(meta.get("max_lbts") or 0),
                "zt_count": int(meta.get("zt_count") or 0),
                "height_score": _handoff_height_score(
                    rank=meta.get("rank"),
                    max_lbts=int(meta.get("max_lbts") or 0),
                    zt_count=int(meta.get("zt_count") or 0),
                ),
            })

        days_out.append(
            {
                "date": d,
                "missing": missing,
                "top": labels,
                "enter": enter,
                "exit": exit_,
                "stay": stay,
                "cells": cells,
                "index": index,
            }
        )
        if not missing:
            prev_labels = labels
            prev_set = cur_set
            prev_index = index

    # asof 接力：承接昨日主线 vs 新晋抢戏（成员集合不变，排序按高度升华）
    handoff: dict[str, Any] = {
        "carry": [],
        "intrude": [],
        "drop": [],
        "carry_detail": [],
        "intrude_detail": [],
        "drop_detail": [],
        "prev_date": None,
        "asof_date": None,
        "handoff_n": handoff_n,
    }
    real_days = [x for x in days_out if not x.get("missing") and x.get("top")]
    if len(real_days) >= 2:
        prev_d, asof_d = real_days[-2], real_days[-1]
        prev_ix = prev_d.get("index") or {}
        asof_ix = asof_d.get("index") or {}
        handoff["prev_date"] = prev_d["date"]
        handoff["asof_date"] = asof_d["date"]

        carry_rows = [
            _build_handoff_row(
                lab, role="carry", now=asof_ix.get(lab), prev=prev_ix.get(lab),
            )
            for lab in (asof_d.get("stay") or [])
        ]
        intrude_rows = [
            _build_handoff_row(
                lab, role="intrude", now=asof_ix.get(lab), prev=None,
            )
            for lab in (asof_d.get("enter") or [])
        ]
        drop_rows = [
            _build_handoff_row(
                lab, role="drop", now=None, prev=prev_ix.get(lab),
            )
            for lab in (asof_d.get("exit") or [])
        ]
        carry_rows = _sort_carry(carry_rows)[:handoff_n]
        intrude_rows = _sort_intrude(intrude_rows)[:handoff_n]
        drop_rows = _sort_drop(drop_rows)[:handoff_n]
        handoff["carry_detail"] = carry_rows
        handoff["intrude_detail"] = intrude_rows
        handoff["drop_detail"] = drop_rows
        # 兼容旧字段：仍是 label 列表（已按高度排序）
        handoff["carry"] = [r["label"] for r in carry_rows]
        handoff["intrude"] = [r["label"] for r in intrude_rows]
        handoff["drop"] = [r["label"] for r in drop_rows]
    elif len(real_days) == 1:
        asof_d = real_days[0]
        asof_ix = asof_d.get("index") or {}
        handoff["asof_date"] = asof_d["date"]
        intrude_rows = [
            _build_handoff_row(
                lab, role="intrude", now=asof_ix.get(lab), prev=None,
            )
            for lab in (asof_d.get("top") or [])
        ]
        intrude_rows = _sort_intrude(intrude_rows)[:handoff_n]
        handoff["intrude_detail"] = intrude_rows
        handoff["intrude"] = [r["label"] for r in intrude_rows]

    # days 对外可不带庞大 index（减小 payload）；cells 已含高度
    for day in days_out:
        day.pop("index", None)

    return {
        "ok": True,
        "top_k": top_k,
        "n": len(days_out),
        "dates": [d.get("date") for d in days_out],
        "days": days_out,
        "handoff": handoff,
        "note": (
            f"Top{top_k} 日切交接：↑新进 / ↓掉出 / =留守；"
            f"接力卡各取高度 Top{handoff_n}（名次×连板×宽度）"
        ),
    }


def _streak(present_hist: list[bool]) -> int:
    """截至末日的连续上榜天数（末尾 streak）。"""
    s = 0
    for v in reversed(present_hist):
        if not v:
            break
        s += 1
    return s


def max_streak(present_hist: list[bool]) -> int:
    """窗口内最长连续上榜天数。"""
    best = cur = 0
    for v in present_hist:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _tanh(x: float) -> float:
    """纯库实现，避免依赖 math 以外的行为差异。"""
    # 稳定版 tanh
    if x > 20:
        return 1.0
    if x < -20:
        return -1.0
    e2 = math.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0)


def gap_count(present_hist: list[bool]) -> int:
    """首末上榜之间的断层次数（True→False 岛）。回流越多越碎。"""
    if not any(present_hist):
        return 0
    first = next(i for i, v in enumerate(present_hist) if v)
    last = (
        len(present_hist)
        - 1
        - next(i for i, v in enumerate(reversed(present_hist)) if v)
    )
    gaps = 0
    in_gap = False
    for i in range(first, last + 1):
        if not present_hist[i]:
            if not in_gap:
                gaps += 1
                in_gap = True
        else:
            in_gap = False
    return gaps


def compute_persistence_metrics(
    *,
    present_hist: list[bool],
    rank_hist: list[int | None] | None = None,
    zt_count_hist: list[int | None] | None = None,
    net_inflow_hist: list[float | None] | None = None,
    top_n: int = 30,
    window_n: int | None = None,
) -> dict[str, Any]:
    """题材持续度专业评分（A 股短线主线口径，规则可测）。

    分量（均映射到 [0,1] 后加权）：
      C 连续性 = 当前连续/最长连续/覆盖率，并按断层罚分
      Q 排名质量 = 上榜日的相对名次（名次越好越高）
      M 动量 = 末段连续窗内名次改善（升=正）
      F 资金确认 = 上榜日净流入为正的比例 + 量级软饱和
      Z 涨停强度 = 上榜日均涨停家数相对基准

    综合分 persist_score ∈ [0,100]：
      无资金：  0.40C + 0.30Q + 0.20M + 0.10Z
      有资金：  0.32C + 0.24Q + 0.16M + 0.18F + 0.10Z
    """
    present = [bool(v) for v in (present_hist or [])]
    ranks = list(rank_hist or [])
    zts = list(zt_count_hist or [])
    nets = list(net_inflow_hist or [])
    w = max(1, int(window_n or len(present) or 1))
    top_n = max(3, int(top_n or 30))
    # 对齐长度
    while len(ranks) < len(present):
        ranks.append(None)
    while len(zts) < len(present):
        zts.append(None)
    while len(nets) < len(present):
        nets.append(None)

    streak = _streak(present)
    ms = max_streak(present)
    days_in = sum(1 for v in present if v)
    gaps = gap_count(present)
    cov = days_in / float(w)
    streak_n = streak / float(w)
    max_n = ms / float(w)
    # 连续性：强调「现在还在」与「曾经最长」，覆盖作底；断层罚 15%/次，最多 4 次
    s_raw = 0.55 * streak_n + 0.35 * max_n + 0.10 * cov
    continuity = _clip01(s_raw * (1.0 - 0.15 * min(gaps, 4)) * (0.55 + 0.45 * cov))

    # 排名质量：相对 TopN 线性映射 + MRR 混合
    rank_on = [
        int(r)
        for r, on in zip(ranks, present, strict=False)
        if on and r is not None and int(r) > 0
    ]
    if rank_on:
        rel = [max(0.0, 1.0 - (r - 1) / float(max(top_n - 1, 1))) for r in rank_on]
        mrr = sum(1.0 / r for r in rank_on) / len(rank_on)
        mrr_n = _clip01(mrr)  # rank1 → 1.0
        rank_quality = _clip01(0.65 * (sum(rel) / len(rel)) + 0.35 * mrr_n)
        mean_rank = round(sum(rank_on) / len(rank_on), 2)
        best_rank = min(rank_on)
    else:
        rank_quality = 0.0
        mean_rank = None
        best_rank = None
        mrr = 0.0

    # 动量：取末段连续上榜的名次差（首−末，正=升）；不足则用全窗首末
    seg_r: list[int] = []
    for r, on in zip(reversed(ranks), reversed(present), strict=False):
        if not on:
            break
        if r is not None and int(r) > 0:
            seg_r.append(int(r))
    seg_r.reverse()
    if len(seg_r) < 2:
        # 回退：全窗首次与末次上榜名次
        first = next(
            (int(r) for r, on in zip(ranks, present, strict=False) if on and r), None
        )
        last = next(
            (
                int(r)
                for r, on in zip(reversed(ranks), reversed(present), strict=False)
                if on and r
            ),
            None,
        )
        delta = (first - last) if (first is not None and last is not None) else 0
    else:
        delta = seg_r[0] - seg_r[-1]
    # tanh 映射：约 ±3 名封顶
    momentum = _clip01(0.5 + 0.5 * _tanh(delta / 2.5))

    # 涨停强度：相对 8 家软饱和（短线主题日均涨停常见量级）
    zt_on = [
        float(z) for z, on in zip(zts, present, strict=False) if on and z is not None
    ]
    if zt_on:
        zt_mean = sum(zt_on) / len(zt_on)
        zt_intensity = _clip01(zt_mean / 8.0)
    else:
        zt_mean = 0.0
        zt_intensity = 0.0

    # 资金确认：仅统计「上榜且有资金」的日
    fund_vals = [
        float(n) for n, on in zip(nets, present, strict=False) if on and n is not None
    ]
    fund_available = bool(fund_vals)
    if fund_available:
        pos_ratio = sum(1 for v in fund_vals if v > 0) / len(fund_vals)
        # softsign(|net|/3亿) → 量级，再按符号平均
        mag = sum(_tanh(v / 3.0e8) for v in fund_vals) / len(fund_vals)
        fund_confirm = _clip01(0.70 * pos_ratio + 0.30 * max(0.0, mag))
        fund_pos_days = sum(1 for v in fund_vals if v > 0)
        fund_days = len(fund_vals)
    else:
        fund_confirm = 0.5  # 中性，不参与加权时不影响
        fund_pos_days = 0
        fund_days = 0

    if fund_available:
        score = 100.0 * (
            0.32 * continuity
            + 0.24 * rank_quality
            + 0.16 * momentum
            + 0.18 * fund_confirm
            + 0.10 * zt_intensity
        )
        formula = "0.32C+0.24Q+0.16M+0.18F+0.10Z"
    else:
        score = 100.0 * (
            0.40 * continuity
            + 0.30 * rank_quality
            + 0.20 * momentum
            + 0.10 * zt_intensity
        )
        formula = "0.40C+0.30Q+0.20M+0.10Z"

    # 逐日：名次相对昨日变化（正=升）、当日质量分
    rank_delta_hist: list[int | None] = []
    day_score_hist: list[float | None] = []
    fund_confirm_hist: list[bool | None] = []
    prev_rank: int | None = None
    for i, on in enumerate(present):
        r = ranks[i]
        n = nets[i]
        if not on or r is None:
            rank_delta_hist.append(None)
            day_score_hist.append(None)
            fund_confirm_hist.append(None)
            if not on:
                prev_rank = None
            continue
        ri = int(r)
        if prev_rank is not None:
            rank_delta_hist.append(prev_rank - ri)
        else:
            rank_delta_hist.append(0)
        rq = max(0.0, 1.0 - (ri - 1) / float(max(top_n - 1, 1)))
        if n is not None:
            fc = n > 0
            fund_confirm_hist.append(fc)
            day_score_hist.append(
                round(100.0 * (0.7 * rq + 0.3 * (1.0 if fc else 0.0)), 1)
            )
        else:
            fund_confirm_hist.append(None)
            day_score_hist.append(round(100.0 * rq, 1))
        prev_rank = ri

    return {
        "continuity": round(continuity, 4),
        "rank_quality": round(rank_quality, 4),
        "momentum": round(momentum, 4),
        "fund_confirm": round(fund_confirm, 4),
        "zt_intensity": round(zt_intensity, 4),
        "persist_score": round(score, 1),
        "persist_formula": formula,
        "fund_available": fund_available,
        "gap_count": gaps,
        "coverage": round(cov, 4),
        "mean_rank": mean_rank,
        "best_rank": best_rank,
        "mrr": round(mrr, 4) if rank_on else 0.0,
        "rank_delta": int(delta),
        "zt_mean": round(zt_mean, 2),
        "fund_pos_days": fund_pos_days,
        "fund_days": fund_days,
        "rank_delta_hist": rank_delta_hist,
        "day_score_hist": day_score_hist,
        "fund_confirm_hist": fund_confirm_hist,
    }


def apply_persistence_metrics(
    theme: dict[str, Any],
    *,
    top_n: int = 30,
    window_n: int | None = None,
) -> dict[str, Any]:
    """就地/拷贝写入持续度分量；有 net_inflow_hist 时自动启用 F 加权。"""
    present = list(theme.get("present_hist") or [])
    metrics = compute_persistence_metrics(
        present_hist=present,
        rank_hist=list(theme.get("rank_hist") or []),
        zt_count_hist=list(theme.get("zt_count_hist") or []),
        net_inflow_hist=list(theme.get("net_inflow_hist") or []),
        top_n=top_n,
        window_n=window_n if window_n is not None else len(present),
    )
    out = dict(theme)
    out.update(metrics)
    return out


def _src_weight(src: str | None) -> float:
    """资金来源可信度权重：精确 > 软填 > TDX 代理。"""
    s = str(src or "")
    if s == "em_exact":
        return 1.0
    if s == "em_soft":
        return 0.85
    if s == "tdx_proxy":
        return 0.70
    return 0.80


def compute_fund_flow_metrics(
    *,
    net_inflow_hist: list[float | None] | None = None,
    large_force_hist: list[float | None] | None = None,
    super_inflow_hist: list[float | None] | None = None,
    big_inflow_hist: list[float | None] | None = None,
    present_hist: list[bool] | None = None,
    fund_source_hist: list[str | None] | None = None,
    scale_yi: float = 3.0,
) -> dict[str, Any]:
    """题材资金流专业评分（A 股概念短线口径，规则可测）。

    分量（[0,1]）后加权为 fund_score ∈ [0,100]：
      Mag  量级 = 0.5 + 0.5·加权均值 tanh(净流入/(scale_yi 亿))
      Cons 持续性 = 正流入日占比（来源加权）× (0.7+0.3·末段正流入连续/3)
      Struct 结构 = 主力(超大+大)与净流入同向且占优
      FMom 动量 = 近3日加权和对前3日；tanh 映射
      Align 对齐 = 上榜日净流入为正的占比（无上榜序列则退化为 Cons）

    公式：fund_score = 100·(0.28Mag + 0.22Cons + 0.22Struct + 0.16FMom + 0.12Align)
    无有效资金日 → fund_score=None，分量中性 0.5。
    """
    nets = list(net_inflow_hist or [])
    lfs = list(large_force_hist or [])
    supers = list(super_inflow_hist or [])
    bigs = list(big_inflow_hist or [])
    present = list(present_hist or [])
    sources = list(fund_source_hist or [])
    n = len(nets)
    while len(lfs) < n:
        lfs.append(None)
    while len(supers) < n:
        supers.append(None)
    while len(bigs) < n:
        bigs.append(None)
    while len(present) < n:
        present.append(False)
    while len(sources) < n:
        sources.append(None)
    scale = max(0.5, float(scale_yi)) * 1.0e8

    # 有效样本（带来源权重）
    samples: list[tuple[float, float, str | None]] = []
    for i, v in enumerate(nets):
        if v is None:
            continue
        w = _src_weight(sources[i])
        samples.append((float(v), w, sources[i]))

    if not samples:
        return {
            "fund_mag": 0.5,
            "fund_cons": 0.5,
            "fund_struct": 0.5,
            "fund_fmom": 0.5,
            "fund_align": 0.5,
            "fund_score": None,
            "fund_formula": "0.28Mag+0.22Cons+0.22Struct+0.16FMom+0.12Align",
            "fund_pos_w": 0.0,
            "fund_obs_n": 0,
            "fund_exact_n": 0,
            "fund_proxy_n": 0,
            "fund_soft_n": 0,
            "net_delta_hist": [None] * n,
            "fund_day_score_hist": [None] * n,
            "fund_pos_streak": 0,
            "sum_net_w": None,
            "mean_net_w": None,
        }

    w_sum = sum(w for _, w, _ in samples) or 1.0
    # Mag：有符号量级，流入偏高分
    mag_raw = sum(_tanh(v / scale) * w for v, w, _ in samples) / w_sum
    fund_mag = _clip01(0.5 + 0.5 * mag_raw)

    # Cons：正流入占比 + 末段正连续
    pos_w = sum(w for v, w, _ in samples if v > 0)
    fund_cons_base = pos_w / w_sum
    pos_streak = 0
    for v in reversed(nets):
        if v is None:
            continue
        if v > 0:
            pos_streak += 1
        else:
            break
    fund_cons = _clip01(fund_cons_base * (0.70 + 0.30 * min(pos_streak, 3) / 3.0))

    # Struct：主力确认（优先 large_force；否则 super+big）
    struct_num = 0.0
    struct_den = 0.0
    for i, net in enumerate(nets):
        if net is None:
            continue
        w = _src_weight(sources[i])
        lf = lfs[i]
        if lf is None and (supers[i] is not None or bigs[i] is not None):
            lf = float(supers[i] or 0) + float(bigs[i] or 0)
        if lf is None:
            continue
        lf = float(lf)
        same_dir = (
            (net > 0 and lf > 0)
            or (net < 0 and lf < 0)
            or (abs(net) < 1e6 and abs(lf) < 1e6)
        )
        share = abs(lf) / max(abs(net), 1.0e6)
        share_n = _clip01(share)  # 主力占净流入比例，>1 仍按 1
        cell = (0.55 if same_dir else 0.15) + 0.45 * share_n * (1.0 if lf > 0 else 0.35)
        struct_num += _clip01(cell) * w
        struct_den += w
    fund_struct = _clip01(struct_num / struct_den) if struct_den > 0 else 0.5

    # FMom：近3 vs 前3（按有值日，不是日历硬切）
    valued = [
        (i, float(nets[i]), _src_weight(sources[i]))
        for i in range(n)
        if nets[i] is not None
    ]
    if len(valued) >= 4:
        recent = valued[-3:]
        prior = valued[-6:-3] if len(valued) >= 6 else valued[:-3]
        r_sum = sum(v * w for _, v, w in recent)
        p_sum = sum(v * w for _, v, w in prior) if prior else 0.0
        # 用日均差，避免样本数不等
        r_avg = r_sum / max(1e-9, sum(w for _, _, w in recent))
        p_avg = p_sum / max(1e-9, sum(w for _, _, w in prior)) if prior else 0.0
        fund_fmom = _clip01(0.5 + 0.5 * _tanh((r_avg - p_avg) / scale))
    elif len(valued) >= 2:
        fund_fmom = _clip01(0.5 + 0.5 * _tanh((valued[-1][1] - valued[0][1]) / scale))
    else:
        fund_fmom = 0.5

    # Align：上榜日资金为正
    align_num = 0.0
    align_den = 0.0
    for i, net in enumerate(nets):
        if net is None:
            continue
        if present and i < len(present) and not present[i]:
            continue
        w = _src_weight(sources[i])
        align_den += w
        if net > 0:
            align_num += w
    fund_align = _clip01(align_num / align_den) if align_den > 0 else fund_cons_base

    score = 100.0 * (
        0.28 * fund_mag
        + 0.22 * fund_cons
        + 0.22 * fund_struct
        + 0.16 * fund_fmom
        + 0.12 * fund_align
    )

    # 逐日：较昨变化、日分（量级×来源权重，流入偏高）
    net_delta_hist: list[float | None] = []
    day_score_hist: list[float | None] = []
    prev: float | None = None
    for i, v in enumerate(nets):
        if v is None:
            net_delta_hist.append(None)
            day_score_hist.append(None)
            continue
        fv = float(v)
        net_delta_hist.append(None if prev is None else fv - prev)
        w = _src_weight(sources[i])
        day_mag = _clip01(0.5 + 0.5 * _tanh(fv / scale))
        day_score_hist.append(round(100.0 * day_mag * (0.75 + 0.25 * w), 1))
        prev = fv

    exact_n = sum(1 for _, _, s in samples if s == "em_exact")
    soft_n = sum(1 for _, _, s in samples if s == "em_soft")
    proxy_n = sum(1 for _, _, s in samples if s == "tdx_proxy")
    sum_w = sum(v * w for v, w, _ in samples)
    mean_w = sum_w / w_sum

    return {
        "fund_mag": round(fund_mag, 4),
        "fund_cons": round(fund_cons, 4),
        "fund_struct": round(fund_struct, 4),
        "fund_fmom": round(fund_fmom, 4),
        "fund_align": round(fund_align, 4),
        "fund_score": round(score, 1),
        "fund_formula": "0.28Mag+0.22Cons+0.22Struct+0.16FMom+0.12Align",
        "fund_pos_w": round(fund_cons_base, 4),
        "fund_obs_n": len(samples),
        "fund_exact_n": exact_n,
        "fund_proxy_n": proxy_n,
        "fund_soft_n": soft_n,
        "net_delta_hist": net_delta_hist,
        "fund_day_score_hist": day_score_hist,
        "fund_pos_streak": pos_streak,
        "sum_net_w": round(sum_w, 2),
        "mean_net_w": round(mean_w, 2),
    }


def apply_fund_flow_metrics(theme: dict[str, Any]) -> dict[str, Any]:
    """写入资金流专业分量（依赖已挂好的 *_hist），并挂延续/一日游裁决。"""
    metrics = compute_fund_flow_metrics(
        net_inflow_hist=list(theme.get("net_inflow_hist") or []),
        large_force_hist=list(theme.get("large_force_hist") or []),
        super_inflow_hist=list(theme.get("super_inflow_hist") or []),
        big_inflow_hist=list(theme.get("big_inflow_hist") or []),
        present_hist=list(theme.get("present_hist") or []),
        fund_source_hist=list(theme.get("fund_source_hist") or []),
    )
    out = dict(theme)
    out.update(metrics)
    try:
        from quant.analysis.theme_continuation import apply_continuation_verdict

        out = apply_continuation_verdict(out, top_n=int(theme.get("top_n") or 30))
    except Exception:
        pass
    return out


def build_asof_theme_rank_matrix(
    daily_boards: list[dict[str, Any]],
    *,
    top_n: int = 30,
) -> list[dict[str, Any]]:
    """asof 日 TopN 题材 × 窗内每日「全市场题材榜」名次。

    行固定为末日（asof）榜前 top_n；格内为该题材在当日完整日榜中的名次
    （不截断到 TopN，故可出现 >top_n 的历史名次；当日未出现则为 None）。
    """
    top_n = max(3, min(50, int(top_n or 30)))
    if not daily_boards:
        return []
    asof_items = list((daily_boards[-1] or {}).get("items") or [])[:top_n]
    # 每日完整榜：label → 1-based rank（同名取首次）
    day_maps: list[dict[str, int]] = []
    zt_maps: list[dict[str, int]] = []
    for day in daily_boards:
        m: dict[str, int] = {}
        z: dict[str, int] = {}
        for i, it in enumerate(day.get("items") or []):
            lab = str(it.get("label") or it.get("name") or "").strip()
            if not lab or lab in m:
                continue
            m[lab] = i + 1
            try:
                z[lab] = int(it.get("zt_count") or it.get("count") or 0)
            except (TypeError, ValueError):
                z[lab] = 0
        day_maps.append(m)
        zt_maps.append(z)

    rows: list[dict[str, Any]] = []
    for i, it in enumerate(asof_items):
        lab = str(it.get("label") or it.get("name") or "").strip()
        if not lab:
            continue
        # 未上榜：记当日榜长+1，甘特铺满；present 仍按真实上榜
        rank_hist: list[int | None] = []
        present_hist: list[bool] = []
        for m in day_maps:
            if lab in m:
                rank_hist.append(int(m[lab]))
                present_hist.append(True)
            elif m:
                rank_hist.append(len(m) + 1)
                present_hist.append(False)
            else:
                rank_hist.append(None)
                present_hist.append(False)
        zt_hist: list[int | None] = [
            (zt_maps[di].get(lab) if present_hist[di] else None)
            for di in range(len(day_maps))
        ]
        # 较昨名次变化（正=升）
        rank_delta_hist: list[int | None] = []
        prev: int | None = None
        for r, on in zip(rank_hist, present_hist, strict=False):
            if not on or r is None:
                rank_delta_hist.append(None)
                if not on:
                    prev = None
                continue
            ri = int(r)
            rank_delta_hist.append(0 if prev is None else prev - ri)
            prev = ri
        streak = _streak(present_hist)
        ms = max_streak(present_hist)
        days_in = sum(1 for v in present_hist if v)
        asof_rank = i + 1
        today_rank = rank_hist[-1] if rank_hist else None
        row: dict[str, Any] = {
            "label": lab,
            "asof_rank": asof_rank,
            "rank": today_rank,
            "tag": label_rotation(present_hist, rank_hist=rank_hist),
            "streak": streak,
            "max_streak": ms,
            "days_in_top": days_in,
            "zt_count": int(it.get("zt_count") or it.get("count") or 0),
            "avg_turnover": float(it.get("avg_turnover") or 0),
            "mean_turnover": float(it.get("avg_turnover") or 0),
            "hsl_board_n": int(it.get("hsl_board_n") or 0),
            "rank_hist": rank_hist,
            "rank_delta_hist": rank_delta_hist,
            "zt_count_hist": zt_hist,
            "present_hist": present_hist,
            "active": bool(present_hist and present_hist[-1]),
            "row_mode": "asof_top",
        }
        # 用较大 top 基准算质量分（历史名次可能 >30）
        max_r = max((r for r in rank_hist if r is not None), default=top_n)
        row = apply_persistence_metrics(
            row, top_n=max(top_n, int(max_r)), window_n=len(present_hist)
        )
        rows.append(row)
    return rows


def build_persistence(
    daily_boards: list[dict[str, Any]],
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """每日 TopN 内的题材持续度榜。

    主排序：persist_score（连续/排名/动量/涨停）→ max_streak → 上榜天数。
    这是「主线持续」口径，不是单日最强/无序换题材。
    资金确认 F 在挂上 net_inflow_hist 后再调用 apply_persistence_metrics 重算。
    """
    top_n = max(3, min(30, int(top_n or 10)))
    # 日榜截断到 TopN
    clipped = []
    for day in daily_boards:
        items = list(day.get("items") or [])[:top_n]
        clipped.append({**day, "items": items})

    rot = build_rotation(clipped, top_n_track=top_n)
    window_n = int(rot.get("n") or len(rot.get("dates") or []) or 1)
    themes = []
    for t in rot.get("themes") or []:
        present = list(t.get("present_hist") or [])
        ms = max_streak(present)
        days_in = sum(1 for v in present if v)
        row = {
            "label": t.get("label"),
            "tag": t.get("tag"),
            "streak": int(t.get("streak") or 0),
            "max_streak": ms,
            "days_in_top": days_in,
            "rank": t.get("rank"),
            "zt_count": t.get("zt_count") or 0,
            "avg_turnover": float(t.get("avg_turnover") or 0),
            "mean_turnover": float(t.get("mean_turnover") or 0),
            "hsl_board_n": int(t.get("hsl_board_n") or 0),
            "rank_hist": t.get("rank_hist"),
            "zt_count_hist": t.get("zt_count_hist"),
            "turnover_hist": t.get("turnover_hist"),
            "present_hist": present,
            "active": bool(present and present[-1]),
        }
        row = apply_persistence_metrics(row, top_n=top_n, window_n=window_n)
        themes.append(row)

    # 默认榜：综合持续度分 → 最长连续 → 上榜天数 → 窗内均换手 → 当前连续
    themes.sort(
        key=lambda x: (
            -float(x.get("persist_score") or 0),
            -int(x["max_streak"] or 0),
            -int(x["days_in_top"] or 0),
            -float(x.get("mean_turnover") or 0),
            -int(x["streak"] or 0),
            0 if x["active"] else 1,
            x["rank"] if x["rank"] is not None else 999,
            x["label"],
        )
    )
    leaders = [t for t in themes if t["max_streak"] >= 2 or t["streak"] >= 2]
    strongest = (
        themes[0] if themes and int(themes[0].get("max_streak") or 0) > 0 else None
    )
    # 仍在 TopN 的当前连续王（换手作并列打散）
    active_sorted = sorted(
        [t for t in themes if t.get("active")],
        key=lambda x: (
            -int(x["streak"] or 0),
            -int(x["max_streak"] or 0),
            -float(x.get("avg_turnover") or 0),
            -int(x["days_in_top"] or 0),
            x["rank"] if x["rank"] is not None else 999,
            x["label"],
        ),
    )
    active_leader = (
        active_sorted[0]
        if active_sorted and int(active_sorted[0].get("streak") or 0) > 0
        else None
    )
    return {
        "ok": True,
        "asof": rot.get("asof"),
        "n": rot.get("n"),
        "dates": rot.get("dates"),
        "missing_dates": rot.get("missing_dates"),
        "degraded": rot.get("degraded"),
        "top_n": top_n,
        "theme_count": len(themes),
        "themes": themes,
        "leaders": leaders[:15],
        "strongest": strongest,
        "active_leader": active_leader,
        "tag_summary": rot.get("tag_summary"),
    }


def _tag_summary(themes: Iterable[dict[str, Any]]) -> dict[str, int]:
    out = {
        TAG_CONTINUOUS: 0,
        TAG_RETURN: 0,
        TAG_FADE: 0,
        TAG_NEW: 0,
        TAG_FLAT: 0,
    }
    for t in themes:
        k = t.get("tag") or TAG_FLAT
        out[k] = out.get(k, 0) + 1
    return out


def turnover_pct(amount_wan: float, float_mv_yi: float) -> float | None:
    """成交额(万元) / 流通市值(亿元) → 换手率%。

    amount_wan×1e4 / (float_mv_yi×1e8) × 100 = amount_wan / (float_mv_yi×100)
    """
    try:
        a = float(amount_wan or 0)
        m = float(float_mv_yi or 0)
    except (TypeError, ValueError):
        return None
    if a <= 0 or m <= 0:
        return None
    return round(a / (m * 100.0), 4)


def _sort_daily_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """日榜排序：涨停数 → 均换手 → 最高板 → 名称。"""
    items.sort(
        key=lambda x: (
            -int(x.get("zt_count") or 0),
            -float(x.get("avg_turnover") or 0),
            -int(x.get("max_lbts") or 0),
            -float(x.get("sum_amount_wan") or 0),
            str(x.get("label") or ""),
        )
    )
    return items


def daily_items_from_event_nodes(
    nodes: list[dict[str, Any]],
    *,
    turnover_by_code: dict[str, float] | None = None,
    amount_by_code: dict[str, float] | None = None,
    board_type_by_code: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """事件树 nodes → 日榜 items（可附换手）。"""
    turnover_by_code = turnover_by_code or {}
    amount_by_code = amount_by_code or {}
    board_type_by_code = board_type_by_code or {}
    items = []
    for n in nodes or []:
        lab = str(n.get("label") or "").strip()
        if not lab:
            continue
        stocks = n.get("stocks") or []
        turns = []
        amts = []
        hsl_n = 0
        for s in stocks:
            code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
            if len(code) != 6:
                continue
            t = turnover_by_code.get(code)
            if t is None and s.get("turnover_pct") is not None:
                try:
                    t = float(s["turnover_pct"])
                except (TypeError, ValueError):
                    t = None
            if t is not None:
                turns.append(float(t))
            a = amount_by_code.get(code)
            if a is None and s.get("amount_wan") is not None:
                try:
                    a = float(s["amount_wan"])
                except (TypeError, ValueError):
                    a = None
            if a is not None:
                amts.append(float(a))
            bt = board_type_by_code.get(code) or str(s.get("board_type") or "")
            if "换手" in bt:
                hsl_n += 1
        avg_t = round(sum(turns) / len(turns), 4) if turns else 0.0
        items.append(
            {
                "label": lab,
                "zt_count": int(n.get("count") or len(stocks) or 0),
                "max_lbts": int(n.get("max_lbts") or 0),
                "avg_turnover": avg_t,
                "sum_amount_wan": round(sum(amts), 2) if amts else 0.0,
                "hsl_board_n": hsl_n,
                "stocks": list(stocks),
                "source": "event_tree",
            }
        )
    return _sort_daily_items(items)


def daily_items_from_concept_ladder(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """板块天梯 → 日榜（原因缺失时的降级输入）。"""
    items = []
    for r in rows or []:
        lab = str(r.get("name") or "").strip().lstrip("*")
        if not lab:
            continue
        lab = lab.removesuffix("概念")
        items.append(
            {
                "label": lab,
                "zt_count": int(r.get("seal") or r.get("lbts") or 0),
                "max_lbts": int(r.get("height") or r.get("lbts") or 0),
                "avg_turnover": float(r.get("avg_turnover") or 0),
                "sum_amount_wan": float(
                    r.get("amount_wan") or r.get("sum_amount_wan") or 0
                ),
                "hsl_board_n": int(r.get("hsl_board_n") or 0),
                "source": "ladder_fallback",
            }
        )
    return _sort_daily_items(items)


def enrich_daily_items_turnover(
    items: list[dict[str, Any]],
    label_stats: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """用 label → {avg_turnover, sum_amount_wan, hsl_board_n} 回填日榜。"""
    out = []
    for it in items:
        lab = str(it.get("label") or "")
        st = label_stats.get(lab) or label_stats.get(lab.replace("概念", "")) or {}
        row = dict(it)
        if st:
            row["avg_turnover"] = float(
                st.get("avg_turnover") or row.get("avg_turnover") or 0
            )
            row["sum_amount_wan"] = float(
                st.get("sum_amount_wan") or row.get("sum_amount_wan") or 0
            )
            row["hsl_board_n"] = int(
                st.get("hsl_board_n") or row.get("hsl_board_n") or 0
            )
        else:
            row.setdefault("avg_turnover", 0.0)
            row.setdefault("sum_amount_wan", 0.0)
            row.setdefault("hsl_board_n", 0)
        out.append(row)
    return _sort_daily_items(out)
