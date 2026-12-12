"""轮动双状态：活跃状态 × 排名状态（P1）。

活跃：ACTIVE / WEAKENING / DORMANT / REACTIVATED
排名：RISING / STABLE / FALLING / OUT_OF_RANK
"""
from __future__ import annotations

from typing import Any

ACTIVITY = ("ACTIVE", "WEAKENING", "DORMANT", "REACTIVATED")
RANK_STATE = ("RISING", "STABLE", "FALLING", "OUT_OF_RANK")

ACTIVITY_ZH = {
    "ACTIVE": "活跃",
    "WEAKENING": "走弱",
    "DORMANT": "休眠",
    "REACTIVATED": "再激活",
}
RANK_ZH = {
    "RISING": "排名上升",
    "STABLE": "排名稳定",
    "FALLING": "排名下降",
    "OUT_OF_RANK": "跌出榜单",
}

# 回流细分（需强度证据，不能仅因再入榜）
RETURN_TYPES = ("普通回流", "强势回流", "弱修复", "二次发酵", None)


def _i(v: Any, default: int | None = None) -> int | None:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _activity_state(
    present: list[bool], heat_now: float | None, heat_prev: float | None
) -> tuple[str, list[str]]:
    today = bool(present[-1]) if present else False
    earlier = present[:-1] if present else []
    if today:
        if earlier and (False in earlier) and (True in earlier):
            last_true = max(i for i, value in enumerate(earlier) if value)
            if last_true < len(present) - 2:
                return "REACTIVATED", ["休眠后再度上榜 → REACTIVATED"]
            return "ACTIVE", ["近期连续在榜 → ACTIVE"]
        if not any(earlier):
            return "ACTIVE", ["窗口内新出现 → ACTIVE"]
        if (
            heat_now is not None
            and heat_prev is not None
            and float(heat_now) < float(heat_prev) * 0.75
        ):
            return "WEAKENING", ["仍在榜但热度明显下滑 → WEAKENING"]
        return "ACTIVE", ["持续在榜 → ACTIVE"]
    if any(earlier):
        trail_false = 0
        for value in reversed(present):
            if not value:
                trail_false += 1
            else:
                break
        if trail_false <= 2:
            return "WEAKENING", ["近期掉榜 → WEAKENING"]
        return "DORMANT", ["连续缺席 → DORMANT"]
    return "DORMANT", ["窗口内未上榜 → DORMANT"]


def _rank_state(
    ranks: list[int | None], today: bool
) -> tuple[str, int | None, int | None, list[str]]:
    rank_now = ranks[-1] if ranks else None
    rank_prev = ranks[-2] if len(ranks) >= 2 else None
    if not today or rank_now is None:
        return "OUT_OF_RANK", rank_now, rank_prev, ["当日不在指定排名范围 → OUT_OF_RANK"]
    if rank_prev is None:
        return "STABLE", rank_now, rank_prev, ["无前日排名 → STABLE"]
    now, previous = int(rank_now), int(rank_prev)
    if now < previous - 1:
        return "RISING", rank_now, rank_prev, [f"排名 {previous}→{now} → RISING"]
    if now > previous + 1:
        return "FALLING", rank_now, rank_prev, [f"排名 {previous}→{now} → FALLING"]
    return "STABLE", rank_now, rank_prev, [f"排名 {previous}→{now} → STABLE"]


def classify_activity_rank(
    *,
    present_hist: list[bool] | None = None,
    rank_hist: list[int | None] | None = None,
    heat_now: float | None = None,
    heat_prev: float | None = None,
    top_n: int = 30,
) -> dict[str, Any]:
    """present_hist / rank_hist：旧→新，最后一格为 asof。"""
    present = list(present_hist or [])
    ranks = list(rank_hist or [])
    if not present and ranks:
        present = [r is not None and int(r) <= top_n for r in ranks]

    today = bool(present[-1]) if present else False

    # —— 活跃状态 ——
    activity, evidence = _activity_state(present, heat_now, heat_prev)

    # —— 排名状态 ——
    rank_state, rank_now, rank_prev, rank_evidence = _rank_state(ranks, today)
    evidence.extend(rank_evidence)

    return_type = classify_return_type(
        activity=activity,
        rank_state=rank_state,
        heat_now=heat_now,
        heat_prev=heat_prev,
        present_hist=present,
    )

    return {
        "activity_state": activity,
        "activity_state_zh": ACTIVITY_ZH.get(activity, activity),
        "rank_state": rank_state,
        "rank_state_zh": RANK_ZH.get(rank_state, rank_state),
        "rank_now": rank_now,
        "rank_prev": rank_prev,
        "return_type": return_type,
        "evidence": evidence,
        "rule_version": "activity-rank-p1-2026.12",
    }


def classify_return_type(
    *,
    activity: str,
    rank_state: str,
    heat_now: float | None,
    heat_prev: float | None,
    present_hist: list[bool],
) -> str | None:
    """回流细分：必须有强度证据。"""
    if activity != "REACTIVATED":
        return None
    stronger = (
        heat_now is not None
        and heat_prev is not None
        and float(heat_now) >= float(heat_prev) * 1.15
    )
    rising = rank_state == "RISING"
    # 历史上曾连续活跃
    max_streak = 0
    cur = 0
    for v in present_hist:
        if v:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
    if stronger and rising and max_streak >= 3:
        return "二次发酵"
    if stronger or rising:
        return "强势回流"
    if heat_now is not None and heat_prev is not None and float(heat_now) < float(heat_prev):
        return "弱修复"
    return "普通回流"
