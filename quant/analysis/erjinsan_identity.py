"""二进三身份门 + P0–P3 分档 + 精选 TopN + 退出枚举（V2 Phase B/C/D）。

硬门仍用 S_small；身份层决定优先级。
依据：LIANBAN_PIPELINE_PRO_UPGRADE_V2_ELITE + 赵「二板定龙」
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from quant.analysis.yijiner_promote import market_emotion, rate

# 退出原因（Phase D）
EXIT_WEAK_OPEN = "weak_open"
EXIT_NO_PROMOTE = "no_promote"
EXIT_CLARIFICATION = "clarification"
EXIT_LADDER_BREAK = "ladder_break"
EXIT_MA5_DEAD = "ma5_dead"
EXIT_BELOW_EXPECT = "below_expect"

EXIT_REASONS = (
    EXIT_WEAK_OPEN,
    EXIT_NO_PROMOTE,
    EXIT_CLARIFICATION,
    EXIT_LADDER_BREAK,
    EXIT_MA5_DEAD,
    EXIT_BELOW_EXPECT,
)


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _theme_of(row: Mapping[str, Any]) -> str:
    return str(
        row.get("theme") or row.get("best_concept") or row.get("concept") or ""
    ).strip()


def _text(row: Mapping[str, Any], key: str) -> str:
    return str(row.get(key) or "")


def _build_lb2_event(
    row: Mapping[str, Any],
    *,
    prev: Mapping[str, Any],
    nxt: Mapping[str, Any] | None,
    date: str,
    next_date: str,
    next_available: bool,
    prev_date: str,
    emotion: Mapping[str, Any],
    theme: str,
) -> dict[str, Any]:
    if next_available:
        promoted: bool | None = bool(nxt and _i(nxt.get("lbts")) >= 3)
        next_lbts = _i(nxt.get("lbts")) if nxt else 0
    else:
        promoted = None
        next_lbts = 0
    board_type = _text(row, "board_type")
    return {
        "date": date,
        "next_date": next_date,
        "prev_date": prev_date,
        "code": _text(row, "code"),
        "name": _text(row, "name"),
        "market": _text(row, "market"),
        "board": _text(row, "board"),
        "board_type": board_type,
        "lbts": 2,
        "amount_wan": _f(row.get("amount_wan")),
        "float_mv_yi": _f(row.get("float_mv_yi")),
        "close": _f(row.get("close")),
        "limit_price": _f(row.get("limit_price")) or _f(row.get("close")),
        "theme": theme,
        "first_zt_time": _text(row, "first_zt_time"),
        "promoted": promoted,
        "next_lbts": next_lbts,
        "zt_count": emotion["zt_count"],
        "max_lbts": emotion["max_lbts"],
        "promote_proxy": emotion["promote_proxy"],
        "emotion_gate": emotion["emotion_gate"],
        "tradeable": board_type != "一字板",
        "from_yijiner_rec": bool(
            row.get("from_yijiner_rec") or prev.get("from_yijiner_rec")
        ),
    }


def _theme_codes_by_stock(
    rows: Sequence[Mapping[str, Any]],
    code_to_concepts: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    theme_codes: dict[str, str] = {}
    for row in rows:
        code = _text(row, "code")
        theme = _theme_of(row)
        if not theme and code and code in code_to_concepts:
            concepts = list(code_to_concepts.get(code) or [])
            theme = str(concepts[0]) if concepts else ""
        theme_codes[code] = theme
    return theme_codes


def _build_day_lb2_events(
    rows_prev: Sequence[Mapping[str, Any]],
    rows0: Sequence[Mapping[str, Any]],
    rows1: Sequence[Mapping[str, Any]],
    *,
    date: str,
    next_date: str,
    next_available: bool,
    prev_date: str,
    code_to_concepts: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    by_prev = {str(row.get("code")): row for row in rows_prev}
    by_next = {str(row.get("code")): row for row in rows1}
    emotion = market_emotion(rows0)
    theme_codes = _theme_codes_by_stock(rows0, code_to_concepts)
    events: list[dict[str, Any]] = []
    for row in rows0:
        if _i(row.get("lbts")) != 2:
            continue
        code = _text(row, "code")
        if not code:
            continue
        prev = by_prev.get(code)
        if not prev or _i(prev.get("lbts")) != 1:
            continue  # 断板回流 / 非真一进二后
        nxt = by_next.get(code) if next_available else None
        events.append(
            _build_lb2_event(
                row,
                prev=prev,
                nxt=nxt,
                date=date,
                next_date=next_date,
                next_available=next_available,
                prev_date=prev_date,
                emotion=emotion,
                theme=theme_codes.get(code, ""),
            )
        )
    return events


def build_true_lb2_events(
    ladder_by_date: Mapping[str, Sequence[Mapping[str, Any]]],
    dates: Sequence[str],
    *,
    code_to_concepts: Mapping[str, Sequence[str]] | None = None,
    require_next: bool = False,
) -> list[dict[str, Any]]:
    """真·二板：T 日 lbts=2 且 T-1 同代码 lbts=1；晋级= T+1 lbts≥3。

    require_next=False 时，末日仍出候选（promoted=None），供日更使用。
    dates 中的下一交易日缺少梯子键时也视为未成熟，不记作未晋级；
    require_next=True 会跳过这种缺数日。显式空列表仍是有效零涨停观测。
    """
    code_to_concepts = code_to_concepts or {}
    events: list[dict[str, Any]] = []
    for i in range(1, len(dates)):
        prev_date, date = dates[i - 1], dates[i]
        has_next = i + 1 < len(dates)
        next_date = dates[i + 1] if has_next else ""
        next_available = has_next and next_date in ladder_by_date
        if require_next and not next_available:
            continue
        rows0 = list(ladder_by_date.get(date) or [])
        if not rows0:
            continue
        events.extend(
            _build_day_lb2_events(
                list(ladder_by_date.get(prev_date) or []),
                rows0,
                list(ladder_by_date.get(next_date) or []) if has_next else [],
                date=date,
                next_date=next_date,
                next_available=next_available,
                prev_date=prev_date,
                code_to_concepts=code_to_concepts,
            )
        )
    return events


def _small_cap_pass(
    ev: Mapping[str, Any],
    *,
    mv_max: float,
    mv_min: float,
    allow_missing_mv: bool,
) -> tuple[bool, str]:
    mv = _f(ev.get("float_mv_yi"))
    if mv is None or mv <= 0:
        if not allow_missing_mv:
            return False, "缺市值"
        return True, ""
    if mv < mv_min:
        return False, "市值过小"
    if mv > mv_max:
        return False, "市值过大"
    return True, ""


def s_small_pass(
    ev: Mapping[str, Any],
    *,
    min_max_lbts: int = 5,
    mv_max: float = 40.0,
    mv_min: float = 8.0,
    amount_max_yi: float = 10.0,
    drop_yizi: bool = True,
    main_board_only: bool = True,
    allow_missing_mv: bool = False,
) -> tuple[bool, str]:
    """V1 S_small 硬门。

    allow_missing_mv：东财天梯常缺流通市值时，跳过市值上下限（仍过滤明确越界）。
    """
    if drop_yizi and str(ev.get("board_type") or "") == "一字板":
        return False, "一字板"
    if not ev.get("tradeable", True) and drop_yizi:
        return False, "不可交易"
    board = str(ev.get("board") or "")
    # 空 board 放行（TDX 有时缺字段）；显式创业/科创拒绝。
    if (
        main_board_only
        and board
        and board not in ("主板", "上海主板", "深圳主板", "")
        and any(x in board for x in ("创业", "科创", "北证", "ST"))
    ):
        return False, "非主板"
    if "ST" in str(ev.get("name") or ""):
        return False, "ST"
    if _i(ev.get("max_lbts")) < int(min_max_lbts):
        return False, "高度不足"
    cap_ok, cap_reason = _small_cap_pass(
        ev,
        mv_max=mv_max,
        mv_min=mv_min,
        allow_missing_mv=allow_missing_mv,
    )
    if not cap_ok:
        return False, cap_reason
    amt = _f(ev.get("amount_wan"))
    if (
        amt is not None
        and amount_max_yi is not None
        and amt / 1e4 > float(amount_max_yi)
    ):
        return False, "额过大"
    return True, ""


def _theme_groups_and_earliest(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    # 同题材按出现顺序：真二板事件构建时已按日；用代码序稳定
    # 「最早」代理：同题材内若无 first_zt_time，则按 code 排序取第一只为龙1（弱代理）
    # 更好：若有 first_zt_time / theme_seal_rank 则用
    by_theme: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_theme[_theme_of(row) or "_none_"].append(dict(row))

    earliest_codes: set[str] = set()
    for theme, group in by_theme.items():
        if theme == "_none_" or len(group) == 1:
            # 孤立：不算龙1加分，也不强制跟风
            if theme != "_none_" and len(group) == 1:
                earliest_codes.add(str(group[0].get("code")))
            continue

        def _sort_key(x: Mapping[str, Any]) -> tuple:
            sec = x.get("first_zt_time") or x.get("first_seal_time")
            # 字符串 HH:MM:SS 可直接比；缺省靠后
            return (0, str(sec)) if sec else (1, str(x.get("code") or ""))

        ordered = sorted(group, key=_sort_key)
        earliest_codes.add(str(ordered[0].get("code")))
    return by_theme, earliest_codes


def annotate_identity_for_day(
    day_events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """同日事件标注：最高标 / 题材最早二板 / 跟风。"""
    rows = [dict(e) for e in day_events]
    if not rows:
        return []
    max_h = max(_i(e.get("max_lbts")) for e in rows)
    by_theme, earliest_codes = _theme_groups_and_earliest(rows)

    out: list[dict[str, Any]] = []
    for e in rows:
        code = str(e.get("code") or "")
        theme = _theme_of(e)
        # 二板事件：仅当市场最高板==2 时，二板即最高标
        is_max = _i(e.get("lbts")) == max_h and max_h >= 2
        is_earliest = bool(theme) and code in earliest_codes
        n_theme = len(by_theme.get(theme or "_none_", []))
        is_follower = bool(theme) and n_theme >= 2 and not is_earliest
        if not theme and not is_max:
            is_follower = True  # 无题材孤立二板降权
        e["is_max_height"] = is_max
        e["is_theme_earliest_lb2"] = is_earliest
        e["is_follower"] = is_follower
        e["is_yijiner_src"] = bool(e.get("from_yijiner_rec"))
        e["identity_score"] = (
            (30 if is_max else 0)
            + (25 if is_earliest else 0)
            + (10 if e["is_yijiner_src"] else 0)
            - (20 if is_follower else 0)
        )
        out.append(e)
    return out


def annotate_identity(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """按日分组做身份标注。"""
    by_date: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for e in events:
        by_date[str(e.get("date") or "")[:10]].append(e)
    out: list[dict[str, Any]] = []
    for d in sorted(by_date):
        out.extend(annotate_identity_for_day(by_date[d]))
    return out


def assign_priority_tier(
    ev: Mapping[str, Any],
    *,
    emotion_stage: str = "",
    effect: str = "",
    s_small_ok: bool | None = None,
) -> str:
    """V2 P0–P3。"""
    if emotion_stage == "主跌" or effect == "恐慌":
        return "P3"
    if str(ev.get("board_type") or "") == "一字板":
        return "P3"
    if s_small_ok is None:
        ok, _ = s_small_pass(ev)
    else:
        ok = bool(s_small_ok)
    if not ok:
        return "P3"

    identity_ok = bool(ev.get("is_max_height") or ev.get("is_theme_earliest_lb2"))
    follower = bool(ev.get("is_follower"))
    mv = _f(ev.get("float_mv_yi"))
    missing_mv = mv is None or mv <= 0

    if identity_ok and emotion_stage == "主升" and effect != "恐慌" and not missing_mv:
        return "P0"
    # 缺市值有身份：主升最多给 P1（观察级进攻）
    if identity_ok and emotion_stage == "主升" and missing_mv:
        return "P1"
    if not follower:
        if emotion_stage == "高位震荡":
            return "P2"
        return "P1"
    return "P2"


def apply_s_small_and_tiers(
    events: Sequence[Mapping[str, Any]],
    *,
    labels_by_date: Mapping[str, Mapping[str, Any]] | None = None,
    **s_small_kwargs: Any,
) -> list[dict[str, Any]]:
    """挂 s_small_keep + priority + 仓位建议。"""
    labels_by_date = labels_by_date or {}
    identified = annotate_identity(events)
    out: list[dict[str, Any]] = []
    for e in identified:
        row = dict(e)
        ok, reason = s_small_pass(row, **s_small_kwargs)
        row["s_small_keep"] = ok
        row["s_small_drop_reason"] = reason
        ymd = str(row.get("date") or "")[:10]
        lab = labels_by_date.get(ymd) or {}
        stage = str(lab.get("emotion_stage") or "")
        effect = str(lab.get("effect") or "")
        # 无日标签时用事件内 emotion_gate 降级代理
        if not stage:
            eg = str(row.get("emotion_gate") or "")
            if eg == "退潮":
                stage, effect = "主跌", "恐慌"
            elif eg == "主升":
                stage, effect = "主升", "赚钱"
            else:
                stage, effect = "高位震荡", "中性"
        tier = assign_priority_tier(
            row,
            emotion_stage=stage,
            effect=effect,
            s_small_ok=ok,
        )
        row["priority"] = tier
        row["emotion_stage"] = stage
        row["effect"] = effect
        if tier == "P0":
            row["suggest_cheng"] = 2.0
        elif tier == "P1":
            row["suggest_cheng"] = 1.2
        elif tier == "P2":
            row["suggest_cheng"] = 0.5
        else:
            row["suggest_cheng"] = 0.0
        out.append(row)
    return out


def select_tradable_top(
    candidates: Sequence[Mapping[str, Any]],
    *,
    n: int = 3,
    tier_order: Sequence[str] = ("P0", "P1", "P2"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """精选可打 TopN vs 观察池（Phase C）。"""
    pool = [dict(c) for c in candidates if str(c.get("priority") or "") in tier_order]
    rank = {t: i for i, t in enumerate(tier_order)}
    pool.sort(
        key=lambda x: (
            rank.get(str(x.get("priority")), 99),
            -_i(x.get("identity_score")),
            -_f(x.get("open_vs_limit"), 0.0) or 0.0,
            str(x.get("code") or ""),
        )
    )
    top = pool[: max(0, int(n))]
    for i, row in enumerate(top):
        row["pick_rank"] = i + 1
        row["pool"] = "可打"
    watch = pool[max(0, int(n)) :]
    for row in watch:
        row["pick_rank"] = None
        row["pool"] = "观察"
    return top, watch


def classify_exit(
    *,
    weak_open: bool = False,
    promoted: bool | None = None,
    clarification: bool = False,
    ladder_break: bool = False,
    ma5_dead: bool = False,
    below_expect: bool = False,
) -> list[str]:
    """返回触发的退出原因列表（可多选）。"""
    hits: list[str] = []
    if weak_open:
        hits.append(EXIT_WEAK_OPEN)
    if promoted is False:
        hits.append(EXIT_NO_PROMOTE)
    if clarification:
        hits.append(EXIT_CLARIFICATION)
    if ladder_break:
        hits.append(EXIT_LADDER_BREAK)
    if ma5_dead:
        hits.append(EXIT_MA5_DEAD)
    if below_expect:
        hits.append(EXIT_BELOW_EXPECT)
    return hits


def evaluate_ma5_dragon_dead(
    closes: Sequence[float],
    *,
    next_limit_up: bool | None = None,
    next_lbts: int | None = None,
) -> dict[str, Any]:
    """章盟主衰退代理：收盘跌破 5 日线，且次日未涨停/未连板。

    closes: 旧→新，最后一根为判定日收盘；至少 5 根。
    """
    xs = [float(x) for x in closes if x is not None]
    if len(xs) < 5:
        return {
            "ma5_dead": False,
            "below_ma5": False,
            "ma5": None,
            "reason": "样本不足",
        }
    ma5 = sum(xs[-5:]) / 5.0
    below = xs[-1] < ma5
    if not below:
        return {
            "ma5_dead": False,
            "below_ma5": False,
            "ma5": round(ma5, 4),
            "reason": "",
        }
    # 次日未确认死亡则只标 below
    if next_limit_up is True or (next_lbts is not None and int(next_lbts) >= 1):
        return {
            "ma5_dead": False,
            "below_ma5": True,
            "ma5": round(ma5, 4),
            "reason": "跌破MA5但次日仍板/涨停",
        }
    if next_limit_up is None and next_lbts is None:
        return {
            "ma5_dead": False,
            "below_ma5": True,
            "ma5": round(ma5, 4),
            "reason": "跌破MA5待次日确认",
        }
    return {
        "ma5_dead": True,
        "below_ma5": True,
        "ma5": round(ma5, 4),
        "reason": "跌破MA5且次日未板",
    }


def attach_exit_flags(
    events: Sequence[Mapping[str, Any]],
    *,
    weak_open_lt_pct: float = 0.0,
) -> list[dict[str, Any]]:
    """用已有 ret_open_pct / promoted / ma5_dead 挂退出标记。"""
    out: list[dict[str, Any]] = []
    for e in events:
        row = dict(e)
        ret_o = _f(row.get("ret_open_pct"))
        weak = ret_o is not None and ret_o < float(weak_open_lt_pct)
        promoted = row.get("promoted")
        reasons = classify_exit(
            weak_open=weak,
            promoted=bool(promoted) if promoted is not None else None,
            clarification=bool(row.get("clarification")),
            ladder_break=bool(row.get("ladder_break")),
            ma5_dead=bool(row.get("ma5_dead")),
            below_expect=bool(row.get("below_expect")),
        )
        if promoted is True and EXIT_NO_PROMOTE in reasons:
            reasons = [r for r in reasons if r != EXIT_NO_PROMOTE]
        row["exit_reasons"] = reasons
        row["exit_weak_open"] = weak
        row["should_cut_open"] = weak
        out.append(row)
    return out


def summarize_identity_backtest(
    tiered: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """双行对比：S_small 全量 vs 身份 P0。"""
    s_all = [e for e in tiered if e.get("s_small_keep")]
    p0 = [e for e in tiered if e.get("priority") == "P0"]
    p1 = [e for e in tiered if e.get("priority") == "P1"]
    p0p1 = [e for e in tiered if e.get("priority") in ("P0", "P1")]
    followers = [e for e in s_all if e.get("is_follower")]
    identity = [
        e for e in s_all if e.get("is_max_height") or e.get("is_theme_earliest_lb2")
    ]

    def _block(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        st = rate(rows)
        weak_n = sum(1 for r in rows if r.get("exit_weak_open"))
        return {
            "label": label,
            **st,
            "weak_open_n": weak_n,
            "weak_open_pct": round(weak_n / st["n"], 4) if st["n"] else None,
        }

    return {
        "s_small": _block(s_all, "V1 S_small"),
        "identity_any": _block(identity, "S_small∩身份"),
        "p0": _block(p0, "V2 P0"),
        "p1": _block(p1, "V2 P1"),
        "p0_p1": _block(p0p1, "V2 P0∪P1"),
        "followers": _block(followers, "S_small∩跟风"),
    }


def render_identity_backtest_md(summary: Mapping[str, Any]) -> str:
    lines = [
        "# 二进三身份门 vs S_small 盲测",
        "",
        "| 组 | n | 晋级 | 弱开占比 |",
        "|----|---|------|----------|",
    ]
    for key in ("s_small", "identity_any", "p0", "p1", "p0_p1", "followers"):
        b = summary.get(key) or {}
        r = b.get("rate")
        r_s = f"{r:.1%}" if isinstance(r, float) else "-"
        w = b.get("weak_open_pct")
        w_s = f"{w:.1%}" if isinstance(w, float) else "-"
        lines.append(f"| {b.get('label', key)} | {b.get('n', 0)} | {r_s} | {w_s} |")
    lines.extend(
        [
            "",
            "> n&lt;30 标假设；晋级↑但弱开占比↑不算升级成功。",
            "",
        ]
    )
    return "\n".join(lines)
