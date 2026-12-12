"""题材连续度主线 · 命中率提升落地策略（验证冻结版）。

来源：outputs/theme_path_vote/hitrate_lift_2m.json
综合分最优：执行层剔弱开（开盘溢价 < -1% 一律不做）。
次优选题：rank≤10 / streak≥3 / persist≥35（路径存活更好，样本更少）。

NOT_REAL_INTENT；研究投影，不构成买卖建议。
"""
from __future__ import annotations

from typing import Any

VERSION = "theme_hitrate_lift_v1"
INTENT_FLAG = "NOT_REAL_INTENT"

# 综合分冠军（过滤层）
WINNER_FILTER_ID = "E_skip_weak_open"
WEAK_OPEN_FLOOR = -0.01  # 开盘溢价低于此 → skip

# 重选题次优（可与执行层叠加）
PICK_DEFAULTS: dict[str, Any] = {
    "pick": "continuity",
    "max_rank": 10,
    "min_streak": 3,
    "min_persist": 35,
    "tier_ab_only": False,
}

STACK_RECOMMENDED: dict[str, Any] = {
    **PICK_DEFAULTS,
    "open_filter": "skip_lt_weak_open_floor",
    "weak_open_floor": WEAK_OPEN_FLOOR,
    "note": "选题抬连续 + 执行剔弱开；叠加样本会变少，正式轨以执行层冠军为主",
}


def skip_weak_open(open_premium: float | None, *, floor: float = WEAK_OPEN_FLOOR) -> tuple[bool, str]:
    """True=应跳过。开盘缺失不跳过（交由上游缺数处理）。"""
    if open_premium is None:
        return False, "no_open"
    if float(open_premium) < float(floor):
        return True, f"weak_open<{floor * 100:.0f}%"
    return False, "pass"


def apply_hitrate_exec_filter(
    row: dict[str, Any],
    *,
    floor: float = WEAK_OPEN_FLOOR,
) -> tuple[bool, str]:
    """对含 open_premium 的溢价行做执行层过滤。返回 (保留, 原因)。"""
    skipped, why = skip_weak_open(row.get("open_premium"), floor=floor)
    if skipped:
        return False, why
    return True, why


__all__ = [
    "INTENT_FLAG",
    "PICK_DEFAULTS",
    "STACK_RECOMMENDED",
    "VERSION",
    "WEAK_OPEN_FLOOR",
    "WINNER_FILTER_ID",
    "apply_hitrate_exec_filter",
    "skip_weak_open",
]
