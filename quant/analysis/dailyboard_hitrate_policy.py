"""主线批研评分板 · 多窗 + 分数校准冻结版（升华）。

多窗命中率：S_top1_blend_streak3（夺冠 3 窗）
分数校准：outputs/theme_path_vote/dailyboard_score_calibration.md
  · 绝对 blend 分桶近一年几乎不单调（高桶甚至略差）
  · 题材分跨窗高-低约 +7.5pt，弱单调成立
  · streak=3 命中 59.1% > streak=2 的 49.9%；streak≥4 回落
  · 开盘带：昨收口径会夸大强开/极端；开盘买入见 hold 报告
  · T+1 持有：买入当日不可卖；跨窗冠军=连3∩甜区·T+1开盘卖；稳健备选=全样本·T+1收盘卖
排序：可交易 → 连续第3日优先于≥4 → blend → 题材分 → 龙头 → 综合

正收益关注清单见 POSITIVE_RETURN_WATCH。
NOT_REAL_INTENT；研究投影，不构成买卖建议。
"""
from __future__ import annotations

from typing import Any

VERSION = "dailyboard_t1_v6"
INTENT_FLAG = "NOT_REAL_INTENT"
WINNER_ID = "S_top1_blend_streak3"
LAYOUT_WINNER = "tradeable_first_hitrate"
CALIB_WINNER = "theme_score"
EXEC_WINNER = "open_band"
# T+1 合法出场（相对买入日）
HOLD_WINNER = "s3_sweet_t1_open"
HOLD_FALLBACK = "all_t1_close"
T1_EXIT_FOCUS = "t1_open"  # 连3∩甜区默认
T1_EXIT_DEFAULT = "t1_close"  # 一般甜区/稳健
T1_EXIT_MAX = "t2_close"  # 最多看到 T+2 收
# 语义：买入后再过几个可交易日才计划了结（1=T+1）
DEFAULT_HOLD_DAYS = 1
HOLD_DAYS_MAX = 2
MULTIWINDOW_REPORT = "outputs/theme_path_vote/dailyboard_multiwindow_review.md"
CALIBRATION_REPORT = "outputs/theme_path_vote/dailyboard_score_calibration.md"
HOLD_HORIZON_REPORT = "outputs/theme_path_vote/dailyboard_hold_horizon.md"
T1_HOLD_REPORT = "outputs/theme_path_vote/dailyboard_t1_hold.md"
MIN_STREAK = 3

# 想提高正收益概率：夜间结构 → 开盘执行 → T+1 出场
POSITIVE_RETURN_WATCH: list[dict[str, str]] = [
    {
        "id": "streak3",
        "when": "夜间",
        "rule": "优先连续第 3 日主线（≥4 日减弱）",
    },
    {
        "id": "theme_score",
        "when": "夜间",
        "rule": "题材分落在高分位；综合/blend 绝对分不可靠",
    },
    {
        "id": "blend_gate",
        "when": "夜间",
        "rule": "在 streak≥3 池内用题材/剧本等权 blend 取顶",
    },
    {
        "id": "open_band",
        "when": "开盘后",
        "rule": "计划仓做甜区[-1%,+4%]；强开/极端勿市价追",
    },
    {
        "id": "t1_exit",
        "when": "T+1出场",
        "rule": "连3∩甜区优先 T+1 开盘卖；一般甜区 T+1 收盘卖；最多 T+2 收；禁止按 T+0 收盘卖幻想",
    },
]

_ROLE_RANK = {
    "leader": 0,
    "龙头": 0,
    "core": 1,
    "中军": 1,
    "follower": 2,
    "跟风": 2,
}


def _streak(row: dict[str, Any]) -> int:
    ctx = row.get("theme_ctx") or {}
    try:
        return int(ctx.get("streak") or ctx.get("present_streak") or 0)
    except (TypeError, ValueError):
        return 0


def _streak_rank(streak: int) -> int:
    """校准：第 3 日最优，≥4 次之，其余沉底。"""
    if streak == 3:
        return 0
    if streak >= MIN_STREAK:
        return 1
    return 2


def _role_rank(row: dict[str, Any]) -> int:
    role = str(
        row.get("structure_role")
        or row.get("role_zh")
        or (row.get("theme_ctx") or {}).get("structure_role")
        or ""
    )
    return _ROLE_RANK.get(role, 3)


def _theme_dim(row: dict[str, Any]) -> float:
    dims = row.get("dimensions") or {}
    try:
        return float(dims.get("theme") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def blend_score(row: dict[str, Any]) -> float:
    """题材分与剧本分等权；缺维按 0。"""
    dims = row.get("dimensions") or {}
    try:
        theme = float(dims.get("theme") or 0.0)
    except (TypeError, ValueError):
        theme = 0.0
    try:
        playbook = float(dims.get("playbook") or 0.0)
    except (TypeError, ValueError):
        playbook = 0.0
    return round(0.5 * theme + 0.5 * playbook, 4)


def annotate_hitrate_focus(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """就地标注 hitrate_focus / hitrate_blend / board_mode。"""
    focus_n = 0
    tradeable_n = 0
    streak3_n = 0
    for row in rows:
        streak = _streak(row)
        blend = blend_score(row)
        focus = bool(streak >= MIN_STREAK)
        row["hitrate_blend"] = blend
        row["hitrate_focus"] = focus
        row["hitrate_streak"] = streak
        row["hitrate_streak3_sweet"] = bool(streak == 3)
        if focus:
            focus_n += 1
        if streak == 3:
            streak3_n += 1
        if row.get("tradeable"):
            tradeable_n += 1
    mode = "focus" if focus_n else "watch"
    if streak3_n and focus_n:
        mode = "focus_streak3"
    if tradeable_n == 0:
        mode = (
            "watch_untradeable"
            if mode == "watch"
            else ("focus_streak3_untradeable" if streak3_n else "focus_untradeable")
        )
    for row in rows:
        row["board_mode"] = mode
    return rows


def sort_board_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """校准升华排序：可交易 → 连3优先于≥4 → blend → 题材分 → 龙头 → 综合。"""
    annotate_hitrate_focus(rows)
    rows.sort(
        key=lambda r: (
            0 if r.get("tradeable") else 1,
            _streak_rank(int(r.get("hitrate_streak") or 0)),
            -float(r.get("hitrate_blend") or 0.0),
            -_theme_dim(r),
            _role_rank(r),
            -float(r.get("composite") or 0.0),
            str(r.get("symbol") or ""),
        )
    )
    return rows


def board_reliability(rows: list[dict[str, Any]], *, asof: str = "") -> dict[str, Any]:
    """板上可靠性摘要（给 UI / 审计）。"""
    n = len(rows)
    tradeable_n = sum(1 for r in rows if r.get("tradeable"))
    focus_n = sum(1 for r in rows if r.get("hitrate_focus"))
    streak3_n = sum(1 for r in rows if r.get("hitrate_streak3_sweet"))
    deep_n = sum(
        1
        for r in rows
        if (r.get("deep_digest") or {}).get("ok")
        or (r.get("deep_report") or {}).get("ok")
    )
    veto_n = sum(1 for r in rows if str(r.get("strategy_action") or "") == "veto")
    mode = (rows[0].get("board_mode") if rows else "empty") or "empty"
    return {
        "asof": asof,
        "n": n,
        "tradeable_n": tradeable_n,
        "focus_n": focus_n,
        "streak3_n": streak3_n,
        "deep_ok_n": deep_n,
        "deep_ok_share": round(deep_n / n, 4) if n else 0.0,
        "veto_n": veto_n,
        "board_mode": mode,
        "layout_winner": LAYOUT_WINNER,
        "hitrate_winner": WINNER_ID,
        "calib_winner": CALIB_WINNER,
        "exec_winner": EXEC_WINNER,
        "hold_winner": HOLD_WINNER,
        "hold_fallback": HOLD_FALLBACK,
        "t1_exit_focus": T1_EXIT_FOCUS,
        "t1_exit_default": T1_EXIT_DEFAULT,
        "t1_exit_max": T1_EXIT_MAX,
        "default_hold_days": DEFAULT_HOLD_DAYS,
        "hold_days_max": HOLD_DAYS_MAX,
        "policy_version": VERSION,
        "positive_return_watch": list(POSITIVE_RETURN_WATCH),
        "intent_flag": INTENT_FLAG,
    }


__all__ = [
    "CALIBRATION_REPORT",
    "CALIB_WINNER",
    "DEFAULT_HOLD_DAYS",
    "EXEC_WINNER",
    "HOLD_DAYS_MAX",
    "HOLD_FALLBACK",
    "HOLD_HORIZON_REPORT",
    "HOLD_WINNER",
    "INTENT_FLAG",
    "LAYOUT_WINNER",
    "MIN_STREAK",
    "MULTIWINDOW_REPORT",
    "POSITIVE_RETURN_WATCH",
    "T1_EXIT_DEFAULT",
    "T1_EXIT_FOCUS",
    "T1_EXIT_MAX",
    "T1_HOLD_REPORT",
    "VERSION",
    "WINNER_ID",
    "annotate_hitrate_focus",
    "blend_score",
    "board_reliability",
    "sort_board_rows",
]
