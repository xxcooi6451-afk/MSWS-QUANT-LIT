"""题材结构 / 生命周期 / 换手角色（A 股短线口径，规则可测、无 LLM）。

lifecycle: ignite | ferment | diverge | fade | reclaim
structure: leader / core / followers
turnover_role: absorb | diverge | dry | unknown
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

LIFECYCLE_IGNITE = "ignite"
LIFECYCLE_FERMENT = "ferment"
LIFECYCLE_DIVERGE = "diverge"
LIFECYCLE_FADE = "fade"
LIFECYCLE_RECLAIM = "reclaim"

LIFECYCLE_LABEL_ZH = {
    LIFECYCLE_IGNITE: "启动",
    LIFECYCLE_FERMENT: "发酵",
    LIFECYCLE_DIVERGE: "分歧",
    LIFECYCLE_FADE: "退潮",
    LIFECYCLE_RECLAIM: "反核",
}

TURN_ABSORB = "absorb"
TURN_DIVERGE = "diverge"
TURN_DRY = "dry"
TURN_UNKNOWN = "unknown"

TURN_LABEL_ZH = {
    TURN_ABSORB: "承接",
    TURN_DIVERGE: "分歧",
    TURN_DRY: "枯竭",
    TURN_UNKNOWN: "未知",
}


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _code(s: dict[str, Any]) -> str:
    digits = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _turnover_score(turnover: float) -> float:
    if 8.0 <= turnover <= 25.0:
        return 2.0
    if turnover > 35.0:
        return -1.0
    if 3.0 <= turnover < 8.0:
        return 0.5
    return 0.0


def label_lifecycle(
    *,
    streak: int = 0,
    max_streak: int = 0,
    active: bool = False,
    tag: str = "",
    zt_count: int = 0,
    zt_prev: int | None = None,
    mean_turnover: float = 0.0,
    avg_turnover: float = 0.0,
    break_rate: float | None = None,
    promote_rate: float | None = None,
    has_height_board: bool = False,
) -> str:
    """根据连续度 + 涨停质量启发式打生命周期。

    优先级：退潮 → 反核 → 分歧 → 发酵 → 启动。
    """
    streak = max(0, _i(streak))
    max_streak = max(0, _i(max_streak))
    active = bool(active)
    zt = max(0, _i(zt_count))
    turn = _f(avg_turnover) or _f(mean_turnover)
    br = break_rate if break_rate is not None else None
    pr = promote_rate if promote_rate is not None else None

    if not active:
        return LIFECYCLE_FADE

    # 回流且仍在榜 → 反核；纯新晋用启动。
    if tag == "回流" or (streak == 1 and max_streak >= 2 and active):
        return LIFECYCLE_RECLAIM

    if tag == "新晋" or (streak <= 1 and max_streak <= 1):
        return LIFECYCLE_IGNITE

    # 分歧：高炸板 或 换手抬升且涨停家数下滑
    diverge_break = br is not None and br >= 0.35
    zt_down = zt_prev is not None and zt < zt_prev and zt_prev > 0
    turn_hot = turn >= 18.0
    if diverge_break or (zt_down and turn_hot) or (turn >= 25.0 and streak >= 2):
        return LIFECYCLE_DIVERGE

    # 发酵：连续≥2、晋级尚可、仍有高度板或涨停不塌
    ferment_ok = streak >= 2 or max_streak >= 3
    promote_ok = pr is None or pr >= 0.25
    if ferment_ok and promote_ok and (has_height_board or zt >= 2):
        return LIFECYCLE_FERMENT

    if streak >= 2:
        return LIFECYCLE_FERMENT
    return LIFECYCLE_IGNITE


def turnover_role(
    *,
    avg_turnover: float | None = None,
    mean_turnover: float | None = None,
    is_leader: bool = False,
    break_rate: float | None = None,
    hsl_board_n: int = 0,
) -> str:
    """换手角色：龙头偏承接；跟风高换手+炸板偏分歧；极低换手枯竭。"""
    t = _f(avg_turnover)
    if t <= 0:
        t = _f(mean_turnover)
    if t <= 0:
        return TURN_UNKNOWN
    br = break_rate
    if t < 3.0 and hsl_board_n <= 0:
        return TURN_DRY
    if is_leader:
        if br is not None and br >= 0.4:
            return TURN_DIVERGE
        if t >= 8.0:
            return TURN_ABSORB
        if t < 4.0:
            return TURN_DRY
        return TURN_ABSORB
    # 跟风
    if t >= 20.0 or (br is not None and br >= 0.35):
        return TURN_DIVERGE
    if t >= 10.0:
        return TURN_ABSORB
    if t < 4.0:
        return TURN_DRY
    return TURN_UNKNOWN


def build_structure(
    stocks: Iterable[dict[str, Any]],
    *,
    core_n: int = 3,
    follower_n: int = 8,
) -> dict[str, Any]:
    """从题材成分股构建龙头 / 中军 / 跟风。

    排序键：连板高度 lbts → 封单/成交额 → 换手（适中优先于极端）。
    """
    rows: list[dict[str, Any]] = []
    for s in stocks or []:
        code = _code(s if isinstance(s, dict) else {})
        if not code:
            continue
        lbts = _i(s.get("lbts") or s.get("lianban") or s.get("board"))
        amount = _f(s.get("amount_wan") or s.get("amount"))
        seal = _f(s.get("seal_amount") or s.get("fdje") or s.get("seal"))
        turn = _f(s.get("turnover_pct") or s.get("turnover"))
        rows.append({
            "code": code,
            "name": str(s.get("name") or ""),
            "lbts": lbts,
            "amount_wan": amount,
            "seal": seal,
            "turnover_pct": turn,
            "_score": (
                lbts * 1000.0 + seal * 0.01 + amount * 0.001
                + _turnover_score(turn)
            ),
            "board_type": str(s.get("board_type") or ""),
        })
    rows.sort(key=lambda x: (-x["_score"], x["code"]))
    leader = None
    if rows:
        top = rows[0]
        leader = {
            "code": top["code"],
            "name": top["name"],
            "lbts": top["lbts"],
            "turnover_pct": top["turnover_pct"],
            "board_type": top["board_type"],
        }
    core_end = 1 + max(0, int(core_n))
    follower_end = core_end + max(0, int(follower_n))
    core = [
        {
            "code": r["code"],
            "name": r["name"],
            "lbts": r["lbts"],
            "turnover_pct": r["turnover_pct"],
        }
        for r in rows[1:core_end]
    ]
    followers = [
        {
            "code": r["code"],
            "name": r["name"],
            "lbts": r["lbts"],
            "turnover_pct": r["turnover_pct"],
        }
        for r in rows[core_end:follower_end]
    ]
    return {
        "leader": leader,
        "core": core,
        "followers": followers,
        "n_members": len(rows),
        "universe_tradeable": (
            ([leader["code"]] if leader else [])
            + [c["code"] for c in core]
        ),
    }


def market_mood_brief(stocks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """全市场情绪简报：涨停家数 / 最高板 / 粗晋级代理。"""
    rows = list(stocks or [])
    zt_n = len(rows)
    max_lb = 0
    lb_hist: dict[int, int] = {}
    break_n = 0
    for s in rows:
        lb = _i(s.get("lbts") or s.get("lianban") or 0)
        max_lb = max(max_lb, lb)
        lb_hist[lb] = lb_hist.get(lb, 0) + 1
        bt = str(s.get("board_type") or "")
        if "炸" in bt or s.get("broke") or s.get("break"):
            break_n += 1
    # 粗晋级率代理：2 板及以上 / 涨停总数（非严格昨日晋级）
    high = sum(n for lb, n in lb_hist.items() if lb >= 2)
    promote_proxy = round(high / zt_n, 4) if zt_n else None
    break_rate = round(break_n / zt_n, 4) if zt_n else None
    return {
        "zt_count": zt_n,
        "max_lbts": max_lb,
        "height_board_n": high,
        "promote_proxy": promote_proxy,
        "break_n": break_n,
        "break_rate": break_rate,
    }


def enrich_theme_row(
    theme: dict[str, Any],
    *,
    stocks: list[dict[str, Any]] | None = None,
    zt_prev: int | None = None,
    market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """给持续度/轮动题材行挂 lifecycle + structure + turnover_role。"""
    out = dict(theme)
    stocks = list(stocks or [])
    structure = build_structure(stocks)
    out["structure"] = structure

    zt_hist = list(out.get("zt_count_hist") or [])
    if zt_prev is None and len(zt_hist) >= 2:
        prev = zt_hist[-2]
        zt_prev = int(prev) if prev is not None else None

    turn_hist = [v for v in (out.get("turnover_hist") or []) if v]
    mean_turn = _f(out.get("mean_turnover"))
    avg_turn = _f(out.get("avg_turnover"))
    if not mean_turn and turn_hist:
        mean_turn = sum(float(x) for x in turn_hist) / len(turn_hist)

    br = None
    pr = None
    if market:
        br = market.get("break_rate")
        pr = market.get("promote_proxy")

    has_height = False
    if structure.get("leader") and _i(structure["leader"].get("lbts")) >= 2:
        has_height = True
    if _i(out.get("max_lbts")) >= 2:
        has_height = True

    life = label_lifecycle(
        streak=_i(out.get("streak")),
        max_streak=_i(out.get("max_streak")),
        active=bool(out.get("active")),
        tag=str(out.get("tag") or ""),
        zt_count=_i(out.get("zt_count")),
        zt_prev=zt_prev,
        mean_turnover=mean_turn,
        avg_turnover=avg_turn,
        break_rate=br,
        promote_rate=pr,
        has_height_board=has_height,
    )
    out["lifecycle"] = life
    out["lifecycle_zh"] = LIFECYCLE_LABEL_ZH.get(life, life)

    # 题材级换手角色：发酵/连续期优先窗均换手，避免当日偏低误标枯竭
    role_turn = avg_turn or mean_turn
    if life in (LIFECYCLE_FERMENT, LIFECYCLE_RECLAIM) and mean_turn > 0:
        role_turn = max(role_turn, mean_turn)
    role = turnover_role(
        avg_turnover=role_turn,
        mean_turnover=mean_turn,
        is_leader=True,
        break_rate=br,
        hsl_board_n=_i(out.get("hsl_board_n")),
    )
    if (
        life in (LIFECYCLE_FERMENT, LIFECYCLE_RECLAIM)
        and role == TURN_DRY
        and (_i(out.get("zt_count")) >= 1 or _i(out.get("days_in_top")) >= 3)
    ):
        role = TURN_ABSORB
    out["turnover_role"] = role
    out["turnover_role_zh"] = TURN_LABEL_ZH.get(role, role)
    return out
