"""一进二（首板→晋级）日频基线与因子分层（纯函数）。

口径：
  - 事件日 T = 首板日（lbts == 1）
  - 晋级 = 下一交易日同一代码仍收盘涨停且连板高度 >= 2
  - 情绪 / 主线标签均使用 T 日收盘可知信息（无前视）
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_OFFLINE_LIMIT_NOTE = (
    "- TDX 日线离线池无首封时间/炸板次数；"
    "排除法中「尾盘板/多开板」需东财或分笔补齐后才能启用。"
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


def index_ladder_by_date(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """date(YYYY-MM-DD) -> ladder rows."""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        d = str(r.get("date") or "")[:10]
        if not d:
            continue
        out[d].append(dict(r))
    return dict(out)


def market_emotion(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """T 日情绪：涨停家数 / 最高板 / 粗晋级代理 / 门控档。

    门控三档（功能锁死，与单测一致）：
      主升：最高板≥5 且 涨停≥40
      退潮：最高板≤2 或 涨停<25
      震荡：其余

    升华：补充梯队结构字段与可读原因，不改三档判定。
    mid_board_n 与题材雷达一致，均表示 lbts≥2；
    three_plus_board_n 单独表示 lbts≥3。
    """
    zt_n = len(rows)
    max_lb = 0
    high = 0  # lbts≥2
    three_plus = 0
    first = 0
    for r in rows:
        lb = _i(r.get("lbts"))
        max_lb = max(max_lb, lb)
        if lb == 1:
            first += 1
        if lb >= 2:
            high += 1
        if lb >= 3:
            three_plus += 1
    promote_proxy = round(high / zt_n, 4) if zt_n else None
    if max_lb >= 5 and zt_n >= 40:
        gate = "主升"
        reason = f"高度{max_lb}板且涨停{zt_n}家，梯队厚度足够"
    elif max_lb <= 2 or zt_n < 25:
        gate = "退潮"
        reason = (
            f"高度仅{max_lb}板" if max_lb <= 2 else f"涨停仅{zt_n}家"
        ) + "，亏钱效应风险升高"
    else:
        gate = "震荡"
        reason = (
            f"高度{max_lb}板·涨停{zt_n}·连板占比"
            f"{(promote_proxy or 0) * 100:.0f}%，区间博弈"
        )
    return {
        "zt_count": zt_n,
        "max_lbts": max_lb,
        "height_board_n": high,
        "mid_board_n": high,
        "three_plus_board_n": three_plus,
        "first_board_n": first,
        "promote_proxy": promote_proxy,
        "emotion_gate": gate,
        "emotion_gate_reason": reason,
    }


def concept_overlap_for_day(
    zt_codes: Sequence[str],
    code_to_concepts: Mapping[str, Sequence[str]],
    *,
    exclude_concepts: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """每个涨停代码的最强概念重合度（同日同概念涨停家数）。"""
    excl = exclude_concepts or set()
    concept_hits: dict[str, set[str]] = defaultdict(set)
    for code in zt_codes:
        for c in code_to_concepts.get(code, []) or []:
            name = str(c)
            if not name or name in excl:
                continue
            concept_hits[name].add(code)
    out: dict[str, dict[str, Any]] = {}
    for code in zt_codes:
        best_n = 0
        best_name = ""
        for c in code_to_concepts.get(code, []) or []:
            name = str(c)
            if not name or name in excl:
                continue
            n = len(concept_hits.get(name, ()))
            if n > best_n:
                best_n = n
                best_name = name
        out[code] = {
            "best_concept": best_name,
            "concept_zt_n": best_n,
            "is_mainline": best_n >= 3,
            "is_isolated": best_n <= 1,
        }
    return out


def build_promote_events(
    ladder_by_date: Mapping[str, Sequence[Mapping[str, Any]]],
    dates: Sequence[str],
    *,
    code_to_concepts: Mapping[str, Sequence[str]] | None = None,
    exclude_concepts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """构建首板→次日晋级事件表。"""
    code_to_concepts = code_to_concepts or {}
    events: list[dict[str, Any]] = []
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        rows0 = list(ladder_by_date.get(d0) or [])
        rows1 = list(ladder_by_date.get(d1) or [])
        if not rows0:
            continue
        by1 = {str(r.get("code")): r for r in rows1}
        emo = market_emotion(rows0)
        zt_codes = [str(r.get("code")) for r in rows0 if r.get("code")]
        overlap = concept_overlap_for_day(
            zt_codes,
            code_to_concepts,
            exclude_concepts=exclude_concepts,
        )
        for r in rows0:
            if _i(r.get("lbts")) != 1:
                continue
            code = str(r.get("code") or "")
            if not code:
                continue
            nxt = by1.get(code)
            promoted = bool(nxt and _i(nxt.get("lbts")) >= 2)
            ov = overlap.get(code) or {
                "best_concept": "",
                "concept_zt_n": 0,
                "is_mainline": False,
                "is_isolated": True,
            }
            board = str(r.get("board") or "")
            btype = str(r.get("board_type") or "")
            mv = _f(r.get("float_mv_yi"))
            amt = _f(r.get("amount_wan"))
            events.append(
                {
                    "date": d0,
                    "next_date": d1,
                    "code": code,
                    "name": str(r.get("name") or ""),
                    "market": str(r.get("market") or ""),
                    "board": board,
                    "board_type": btype,
                    "limit_pct": _f(r.get("limit_pct")),
                    "close": _f(r.get("close")),
                    "limit_price": _f(r.get("limit_price")),
                    "amount_wan": amt,
                    "float_mv_yi": mv,
                    "promoted": promoted,
                    "next_lbts": _i(nxt.get("lbts")) if nxt else 0,
                    "best_concept": ov["best_concept"],
                    "concept_zt_n": int(ov["concept_zt_n"]),
                    "is_mainline": bool(ov["is_mainline"]),
                    "is_isolated": bool(ov["is_isolated"]),
                    "zt_count": emo["zt_count"],
                    "max_lbts": emo["max_lbts"],
                    "promote_proxy": emo["promote_proxy"],
                    "emotion_gate": emo["emotion_gate"],
                    "source": str(r.get("source") or ""),
                }
            )
    return events


def _bar_on_day(bars: Sequence[Any], day: int) -> Any | None:
    for bar in bars or ():
        if int(bar[0]) == int(day):
            return bar
    return None


def attach_payoff_from_bars(
    events: Sequence[Mapping[str, Any]],
    bar_data: Mapping[tuple[str, str], Sequence[Any]],
) -> list[dict[str, Any]]:
    """打板口径可交易收益：买入价=T日涨停价，卖出= T+1 开/收。

    bar_data 键为 (market, code)，bar=(date_int,o,h,l,c,amount,volume)。
    一字板标记 tradeable=False（排单买不到），仍计算理论收益供对照。
    """
    out: list[dict[str, Any]] = []
    for ev in events:
        row = dict(ev)
        code = str(row.get("code") or "")
        market = str(row.get("market") or "")
        d0 = str(row.get("date") or "").replace("-", "")[:8]
        d1 = str(row.get("next_date") or "").replace("-", "")[:8]
        bars = None
        if market and code:
            bars = bar_data.get((market, code))
        if bars is None and code:
            # 容错：仅按代码扫一遍
            for (m, c), b in bar_data.items():
                if c == code:
                    bars = b
                    market = m
                    break
        buy = _f(row.get("limit_price")) or _f(row.get("close"))
        day0_bar = _bar_on_day(bars or (), int(d0)) if d0.isdigit() else None
        next_bar = _bar_on_day(bars or (), int(d1)) if d1.isdigit() else None
        day0_open = float(day0_bar[1]) if day0_bar is not None else None
        next_open = float(next_bar[1]) if next_bar is not None else None
        next_close = float(next_bar[4]) if next_bar is not None else None
        row["market"] = market
        row["buy_price"] = buy
        row["day_open"] = day0_open
        row["next_open"] = next_open
        row["next_close"] = next_close
        # T 日开盘位置：开盘价/涨停价（越接近 1 越强）
        if buy and buy > 0 and day0_open is not None:
            row["open_vs_limit"] = round(day0_open / buy, 4)
        else:
            row["open_vs_limit"] = None
        # T+1 执行：次日开盘相对买入价
        if buy and buy > 0 and next_open is not None:
            row["ret_open_pct"] = round((next_open / buy - 1.0) * 100.0, 4)
            row["next_open_vs_buy"] = round(next_open / buy, 4)
        else:
            row["ret_open_pct"] = None
            row["next_open_vs_buy"] = None
        if buy and buy > 0 and next_close is not None:
            row["ret_close_pct"] = round((next_close / buy - 1.0) * 100.0, 4)
        else:
            row["ret_close_pct"] = None
        if "tradeable" not in row:
            row["tradeable"] = str(row.get("board_type") or "") != "一字板"
        out.append(row)
    return out


def open_vs_limit_bucket(ev: Mapping[str, Any]) -> str:
    """T 日开盘/涨停分档。"""
    v = _f(ev.get("open_vs_limit"))
    if v is None:
        return "未知"
    if v >= 0.99:
        return ">=99%"
    if v >= 0.97:
        return "97-99%"
    if v >= 0.95:
        return "95-97%"
    return "<95%"


def next_open_bucket(ev: Mapping[str, Any]) -> str:
    """T+1 开盘相对买入价分档（执行门）。"""
    v = _f(ev.get("ret_open_pct"))
    if v is None:
        return "未知"
    if v >= 5:
        return "强开>=+5%"
    if v >= 0:
        return "平/弱正0~+5%"
    if v >= -3:
        return "弱开-3~0%"
    return "砸开<-3%"


def seal_ratio_bucket(ev: Mapping[str, Any]) -> str:
    """封单/成交额分档（fde÷amount_wan，同为万元）。"""
    v = _f(ev.get("seal_ratio"))
    if v is None:
        # 兼容未预计算：现场算
        fde = _f(ev.get("fde"))
        amt = _f(ev.get("amount_wan"))
        if fde is not None and amt is not None and amt > 0:
            v = fde / amt
    if v is None:
        return "未知"
    if v < 0.05:
        return "<5%勉强"
    if v < 0.10:
        return "5-10%强势"
    if v < 0.20:
        return "10-20%极强"
    return ">=20%极端"


def select_mined_mainline_themes(
    board_items: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 3,
    min_zt: int = 3,
    require_height: bool = False,
) -> list[dict[str, Any]]:
    """从 theme_daily 行业/概念日榜挖掘「主线」题材。

    规则（盘后可知、无前视）：
      1. zt_count >= min_zt
      2. 按 zt_count、max_lbts、sum_amount_wan 降序取 TopK
      3. require_height 时要求 max_lbts >= 2（已有连板确认）
    """
    rows: list[dict[str, Any]] = []
    for it in board_items or []:
        label = str(it.get("label") or "").strip()
        if not label:
            continue
        zt = _i(it.get("zt_count"))
        max_lb = _i(it.get("max_lbts"))
        if zt < int(min_zt):
            continue
        if require_height and max_lb < 2:
            continue
        rows.append(
            {
                "label": label,
                "zt_count": zt,
                "max_lbts": max_lb,
                "sum_amount_wan": _f(it.get("sum_amount_wan")) or 0.0,
                "codes": [
                    str(s.get("code") or "")
                    for s in (it.get("stocks") or [])
                    if s.get("code")
                ],
            }
        )
    rows.sort(
        key=lambda r: (-r["zt_count"], -r["max_lbts"], -float(r["sum_amount_wan"])),
    )
    return rows[: max(1, int(top_k))]


def load_theme_daily_mainlines(
    theme_daily_dir: str,
    dates: Sequence[str],
    *,
    top_k: int = 3,
    min_zt: int = 3,
    require_height: bool = False,
) -> dict[str, dict[str, Any]]:
    """date → {labels, codes, themes, available}。缺日 available=False。"""
    root = Path(theme_daily_dir)
    out: dict[str, dict[str, Any]] = {}
    for ymd in dates:
        d8 = str(ymd).replace("-", "")[:8]
        ymd10 = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        path = root / d8 / "industry_board.json"
        if not path.is_file():
            out[ymd10] = {
                "available": False,
                "labels": set(),
                "codes": set(),
                "themes": [],
                "path": str(path),
            }
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out[ymd10] = {
                "available": False,
                "labels": set(),
                "codes": set(),
                "themes": [],
                "path": str(path),
            }
            continue
        themes = select_mined_mainline_themes(
            payload.get("items") or [],
            top_k=top_k,
            min_zt=min_zt,
            require_height=require_height,
        )
        labels = {t["label"] for t in themes}
        codes: set[str] = set()
        for t in themes:
            codes.update(t["codes"])
        out[ymd10] = {
            "available": True,
            "labels": labels,
            "codes": codes,
            "themes": themes,
            "path": str(path),
        }
    return out


def enrich_events_with_mined_mainline(
    events: Sequence[Mapping[str, Any]],
    mainline_by_date: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """用 theme_daily 挖掘主线给事件打标。

    in_mined_mainline：代码属于当日 Top 主线成分，或东财 theme 命中主线 label。
    """
    out: list[dict[str, Any]] = []
    for ev in events:
        row = dict(ev)
        ymd = str(row.get("date") or "")[:10]
        ml = mainline_by_date.get(ymd) or {}
        labels = set(ml.get("labels") or ())
        codes = set(ml.get("codes") or ())
        theme = str(row.get("theme") or row.get("best_concept") or "").strip()
        code = str(row.get("code") or "")
        hit_code = bool(code and code in codes)
        hit_theme = bool(theme and theme in labels)
        row["mined_mainline_available"] = bool(ml.get("available"))
        row["mined_mainline_labels"] = "|".join(sorted(labels))
        row["in_mined_mainline"] = bool(hit_code or hit_theme)
        row["mined_mainline_via"] = (
            "code" if hit_code else ("theme" if hit_theme else "")
        )
        out.append(row)
    return out


# 题材气候门控：升温/延续确认开仓；退潮/一日游空仓
CLIMATE_ALLOW_VERDICTS = frozenset({"延续优先", "主线发酵"})
CLIMATE_DENY_VERDICTS = frozenset({"一日游", "假回流/退潮"})
CLIMATE_ALLOW_TAGS = frozenset({"连续"})
CLIMATE_DENY_TAGS = frozenset({"退潮"})
CLIMATE_ALLOW_LIFE = frozenset({"ferment", "ignite", "reclaim"})
CLIMATE_DENY_LIFE = frozenset({"fade", "diverge"})


def evaluate_theme_climate(
    *,
    tag: str = "",
    lifecycle: str = "",
    continuation_verdict: str = "",
) -> dict[str, Any]:
    """单题材气候裁决（可无资金）。

    allow：延续确认（verdict）或 连续×升温生命周期；
    deny：一日游/假回流/退潮 tag/fade·diverge；
    其余（试探等）→ allow=False, gate=未确认。
    """
    tag_s = str(tag or "").strip()
    life = str(lifecycle or "").strip().lower()
    verdict = str(continuation_verdict or "").strip()
    if (
        verdict in CLIMATE_DENY_VERDICTS
        or tag_s in CLIMATE_DENY_TAGS
        or life in CLIMATE_DENY_LIFE
    ):
        reason = verdict or tag_s or life or "退潮"
        return {"allow": False, "gate": "退潮/一日游", "reason": reason}
    if verdict in CLIMATE_ALLOW_VERDICTS:
        return {"allow": True, "gate": "延续确认", "reason": verdict}
    if tag_s in CLIMATE_ALLOW_TAGS and life in CLIMATE_ALLOW_LIFE:
        return {
            "allow": True,
            "gate": "升温连续",
            "reason": f"{tag_s}+{life}",
        }
    return {
        "allow": False,
        "gate": "未确认",
        "reason": verdict or tag_s or life or "无匹配",
    }


def evaluate_day_rotation_climate(
    stage_day: Mapping[str, Any] | None,
    *,
    min_stay: int = 2,
) -> dict[str, Any]:
    """rotation_stage 单日交接 → 市场气候粗门。

    stay≥min_stay → 升温/接力；stay=0 且 exit 多 → 退潮日。
    """
    day = dict(stage_day or {})
    if day.get("missing"):
        return {"allow": False, "gate": "缺日", "stay_n": 0, "exit_n": 0, "enter_n": 0}
    stay_n = len(day.get("stay") or [])
    exit_n = len(day.get("exit") or [])
    enter_n = len(day.get("enter") or [])
    if stay_n >= int(min_stay):
        return {
            "allow": True,
            "gate": "接力升温",
            "stay_n": stay_n,
            "exit_n": exit_n,
            "enter_n": enter_n,
        }
    if stay_n == 0 and exit_n >= max(2, enter_n):
        return {
            "allow": False,
            "gate": "交接退潮",
            "stay_n": stay_n,
            "exit_n": exit_n,
            "enter_n": enter_n,
        }
    return {
        "allow": True,
        "gate": "平淡可做",
        "stay_n": stay_n,
        "exit_n": exit_n,
        "enter_n": enter_n,
    }


def load_theme_daily_board_series(
    theme_daily_dir: str,
    *,
    end_ymd: str,
    max_days: int = 40,
) -> list[dict[str, Any]]:
    """读取 theme_daily 行业日榜序列（旧→新），截止 end_ymd。"""
    root = Path(theme_daily_dir)
    end8 = str(end_ymd).replace("-", "")[:8]
    if not root.is_dir():
        return []
    dirs = sorted(
        path.name
        for path in root.iterdir()
        if len(path.name) == 8 and path.name.isdigit() and path.name <= end8
    )
    dirs = dirs[-max(1, int(max_days)) :]
    out: list[dict[str, Any]] = []
    for d8 in dirs:
        ymd10 = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        path = root / d8 / "industry_board.json"
        if not path.is_file():
            out.append({"date": ymd10, "items": [], "missing": True})
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = list(payload.get("items") or [])
        except (OSError, json.JSONDecodeError):
            out.append({"date": ymd10, "items": [], "missing": True})
            continue
        out.append({"date": ymd10, "items": items, "missing": False})
    return out


def build_theme_climate_by_date(
    daily_boards: Sequence[Mapping[str, Any]],
    asof_dates: Sequence[str],
    *,
    lookback: int = 15,
    top_n_track: int = 30,
) -> dict[str, dict[str, Any]]:
    """每个 asof 日：题材 → {tag,lifecycle,verdict,climate_*} + day 交接门。"""
    from quant.analysis.theme_continuation import apply_continuation_verdict
    from quant.analysis.theme_rotation import build_rotation, build_rotation_stage
    from quant.analysis.theme_structure import enrich_theme_row

    boards = [dict(b) for b in daily_boards]
    date_to_i = {str(b.get("date") or "")[:10]: i for i, b in enumerate(boards)}
    out: dict[str, dict[str, Any]] = {}

    for asof in asof_dates:
        ymd = str(asof)[:10]
        if ymd not in date_to_i:
            out[ymd] = {
                "available": False,
                "themes": {},
                "day": {"allow": False, "gate": "缺日榜"},
            }
            continue
        i = date_to_i[ymd]
        start = max(0, i - max(2, int(lookback)) + 1)
        window = boards[start : i + 1]
        rot = build_rotation(window, top_n_track=top_n_track)
        stage = build_rotation_stage(window, top_k=min(10, top_n_track))
        stage_days = list(stage.get("days") or [])
        stage_today = stage_days[-1] if stage_days else {}
        day_gate = evaluate_day_rotation_climate(stage_today)

        themes_idx: dict[str, dict[str, Any]] = {}
        for t in rot.get("themes") or []:
            row0 = dict(t)
            present = list(row0.get("present_hist") or [])
            # build_rotation 未写 active；lifecycle 依赖它，缺省会全标 fade
            if "active" not in row0:
                row0["active"] = (
                    bool(present[-1]) if present else (row0.get("rank") is not None)
                )
            row = enrich_theme_row(row0)
            row = apply_continuation_verdict(row, top_n=top_n_track)
            climate = evaluate_theme_climate(
                tag=str(row.get("tag") or ""),
                lifecycle=str(row.get("lifecycle") or ""),
                continuation_verdict=str(row.get("continuation_verdict") or ""),
            )
            meta = {
                "tag": row.get("tag"),
                "streak": row.get("streak"),
                "max_streak": row.get("max_streak"),
                "lifecycle": row.get("lifecycle"),
                "lifecycle_zh": row.get("lifecycle_zh"),
                "continuation_verdict": row.get("continuation_verdict"),
                "continuation_score": row.get("continuation_score"),
                "climate_allow": bool(climate["allow"]),
                "climate_gate": climate["gate"],
                "climate_reason": climate["reason"],
                "active": bool(row.get("active")),
                "rank": row.get("rank") or row.get("asof_rank"),
            }
            lab = str(row.get("label") or "").strip()
            if lab:
                themes_idx[lab] = meta
                themes_idx[lab.replace("概念", "")] = meta
        out[ymd] = {
            "available": True,
            "themes": themes_idx,
            "day": day_gate,
            "handoff": (stage.get("handoff") or {}),
        }
    return out


def enrich_events_with_theme_climate(
    events: Sequence[Mapping[str, Any]],
    climate_by_date: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """挂题材生命周期 / 延续裁决 / 日交接气候。"""
    try:
        from quant.analysis.theme_alias import normalize_theme_label
    except Exception:  # pragma: no cover

        def normalize_theme_label(name: str) -> str:  # type: ignore
            return str(name or "").strip()

    out: list[dict[str, Any]] = []
    for ev in events:
        row = dict(ev)
        ymd = str(row.get("date") or "")[:10]
        pack = climate_by_date.get(ymd) or {}
        themes = pack.get("themes") or {}
        day = pack.get("day") or {}
        theme = str(row.get("theme") or row.get("best_concept") or "").strip()
        hit = (
            themes.get(theme)
            or themes.get(normalize_theme_label(theme))
            or themes.get(theme.replace("概念", ""))
            or {}
        )
        row["climate_available"] = bool(pack.get("available"))
        row["rotation_tag"] = hit.get("tag") or ""
        row["theme_lifecycle"] = hit.get("lifecycle") or ""
        row["theme_lifecycle_zh"] = hit.get("lifecycle_zh") or ""
        row["continuation_verdict"] = hit.get("continuation_verdict") or ""
        row["continuation_score"] = hit.get("continuation_score")
        row["theme_climate_allow"] = bool(hit.get("climate_allow"))
        row["theme_climate_gate"] = hit.get("climate_gate") or (
            "无题材"
            if theme and pack.get("available")
            else ("缺气候" if not pack.get("available") else "无题材")
        )
        row["theme_climate_reason"] = hit.get("climate_reason") or ""
        row["day_climate_allow"] = bool(day.get("allow"))
        row["day_climate_gate"] = day.get("gate") or ""
        # 综合：日门可通过 且 题材确认升温/延续
        row["climate_allow"] = bool(
            row["climate_available"]
            and row["day_climate_allow"]
            and row["theme_climate_allow"]
        )
        out.append(row)
    return out


def enrich_events_with_fund(
    events: Sequence[Mapping[str, Any]],
    fund_by_date_code: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    confirm_main_over_amount: float = 0.05,
) -> list[dict[str, Any]]:
    """挂 StockDB 当日资金流。

    fund_confirm：主力净流入占当日成交额比例 ≥ ``confirm_main_over_amount``
    （默认 5%；成交额用 ladder ``amount_wan``×1e4 还原为元）。
    仅 ``main>0`` 在涨停日几乎恒真，不能当过滤器。
    """
    out: list[dict[str, Any]] = []
    for ev in events:
        row = dict(ev)
        key = (str(row.get("date") or "")[:10], str(row.get("code") or ""))
        fund = fund_by_date_code.get(key) or {}
        net = _f(fund.get("net_inflow"))
        main = _f(fund.get("main_force_inflow"))
        amt_wan = _f(row.get("amount_wan"))
        amount_cny = amt_wan * 1e4 if amt_wan is not None else None
        ratio = None
        if main is not None and amount_cny and amount_cny > 0:
            ratio = main / amount_cny
        row["fund_net_inflow"] = net
        row["fund_main_force"] = main
        row["fund_super"] = _f(fund.get("super_inflow"))
        row["fund_big"] = _f(fund.get("big_inflow"))
        row["fund_main_over_amount"] = round(ratio, 6) if ratio is not None else None
        row["fund_enriched"] = bool(fund)
        row["fund_confirm"] = bool(
            ratio is not None and ratio >= float(confirm_main_over_amount)
        )
        out.append(row)
    return out


def payoff_stats(
    rows: Sequence[Mapping[str, Any]],
    *,
    ret_key: str = "ret_close_pct",
    only_tradeable: bool = True,
) -> dict[str, Any]:
    """可交易期望：均值/中位/胜率（收益单位：百分点）。"""
    xs: list[float] = []
    for r in rows:
        if only_tradeable and not r.get("tradeable", True):
            continue
        v = _f(r.get(ret_key))
        if v is None:
            continue
        xs.append(float(v))
    n = len(xs)
    if n == 0:
        return {
            "n": 0,
            "mean_pct": None,
            "median_pct": None,
            "win_rate": None,
            "ret_key": ret_key,
            "only_tradeable": only_tradeable,
        }
    xs_sorted = sorted(xs)
    mid = (
        xs_sorted[n // 2]
        if n % 2 == 1
        else (xs_sorted[n // 2 - 1] + xs_sorted[n // 2]) / 2.0
    )
    wins = sum(1 for x in xs if x > 0)
    return {
        "n": n,
        "mean_pct": round(sum(xs) / n, 4),
        "median_pct": round(mid, 4),
        "win_rate": round(wins / n, 4),
        "ret_key": ret_key,
        "only_tradeable": only_tradeable,
    }


def summarize_dual_objective(
    events: Sequence[Mapping[str, Any]],
    scheme_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """双目标：晋级率 + 打板可交易期望（可按资金确认切分）。"""
    base_summary = summarize_baseline(events, scheme_rows)
    kept = [r for r in (scheme_rows or events) if r.get("scheme_a_keep", True)]
    fund_ok = [e for e in events if e.get("fund_confirm")]
    fund_bad = [
        e for e in events if e.get("fund_enriched") and not e.get("fund_confirm")
    ]
    kept_fund = [e for e in kept if e.get("fund_confirm")]
    mined = [e for e in events if e.get("in_mined_mainline")]
    mined_kept = [e for e in kept if e.get("in_mined_mainline")]
    mined_kept_fund = [e for e in mined_kept if e.get("fund_confirm")]
    early = [e for e in events if e.get("is_theme_early")]
    follower = [e for e in events if e.get("is_theme_follower")]
    early_kept = [e for e in kept if e.get("is_theme_early")]
    mined_early = [e for e in mined if e.get("is_theme_early")]
    scheme_mined_early = [e for e in mined_kept if e.get("is_theme_early")]
    climate_ok = [e for e in events if e.get("climate_allow")]
    climate_deny = [
        e
        for e in events
        if e.get("climate_available")
        and not e.get("theme_climate_allow")
        and str(e.get("theme_climate_gate") or "") == "退潮/一日游"
    ]
    climate_kept = [e for e in kept if e.get("climate_allow")]
    climate_early_kept = [e for e in climate_kept if e.get("is_theme_early")]
    # 执行门：T+1 开盘强弱（用已实现 ret_open 分档；弱开看持有到收盘是否更差）
    next_strong = [
        e for e in events if next_open_bucket(e) in ("强开>=+5%", "平/弱正0~+5%")
    ]
    next_weak = [e for e in events if next_open_bucket(e) in ("弱开-3~0%", "砸开<-3%")]
    open_near_limit = [e for e in events if open_vs_limit_bucket(e) == ">=99%"]

    def _dual_block(
        rows: Sequence[Mapping[str, Any]], *, only_tradeable: bool
    ) -> dict[str, Any]:
        return {
            "promote": rate(rows),
            "payoff_close": payoff_stats(
                rows,
                ret_key="ret_close_pct",
                only_tradeable=only_tradeable,
            ),
            "payoff_open": payoff_stats(
                rows,
                ret_key="ret_open_pct",
                only_tradeable=only_tradeable,
            ),
        }

    dual = {
        "all": _dual_block(events, only_tradeable=False),
        "tradeable": {
            "promote": rate([e for e in events if e.get("tradeable", True)]),
            "payoff_close": payoff_stats(
                events,
                ret_key="ret_close_pct",
                only_tradeable=True,
            ),
            "payoff_open": payoff_stats(
                events,
                ret_key="ret_open_pct",
                only_tradeable=True,
            ),
        },
        "scheme_a": _dual_block(kept, only_tradeable=True),
        "fund_confirm": _dual_block(fund_ok, only_tradeable=True),
        "fund_reject": _dual_block(fund_bad, only_tradeable=True),
        "scheme_a_and_fund": _dual_block(kept_fund, only_tradeable=True),
        "mined_mainline": _dual_block(mined, only_tradeable=True),
        "scheme_a_and_mined": _dual_block(mined_kept, only_tradeable=True),
        "scheme_a_mined_and_fund": _dual_block(mined_kept_fund, only_tradeable=True),
        "theme_early": _dual_block(early, only_tradeable=True),
        "theme_follower": _dual_block(follower, only_tradeable=True),
        "scheme_a_and_early": _dual_block(early_kept, only_tradeable=True),
        "mined_and_early": _dual_block(mined_early, only_tradeable=True),
        "scheme_a_mined_and_early": _dual_block(
            scheme_mined_early, only_tradeable=True
        ),
        "climate_allow": _dual_block(climate_ok, only_tradeable=True),
        "climate_deny_fade": _dual_block(climate_deny, only_tradeable=True),
        "scheme_a_and_climate": _dual_block(climate_kept, only_tradeable=True),
        "scheme_a_climate_and_early": _dual_block(
            climate_early_kept, only_tradeable=True
        ),
        "t_open_near_limit": _dual_block(open_near_limit, only_tradeable=True),
        "t1_open_ok": _dual_block(next_strong, only_tradeable=True),
        "t1_open_weak": _dual_block(next_weak, only_tradeable=True),
        "fund_coverage": round(
            sum(1 for e in events if e.get("fund_enriched")) / len(events), 4
        )
        if events
        else None,
        "mined_mainline_coverage": round(
            sum(1 for e in events if e.get("mined_mainline_available")) / len(events), 4
        )
        if events
        else None,
        "mined_mainline_hit_rate": round(
            sum(1 for e in events if e.get("in_mined_mainline")) / len(events), 4
        )
        if events
        else None,
        "theme_early_hit_rate": round(
            sum(1 for e in events if e.get("is_theme_early")) / len(events), 4
        )
        if events
        else None,
        "climate_allow_rate": round(
            sum(1 for e in events if e.get("climate_allow")) / len(events), 4
        )
        if events
        else None,
    }
    base_summary["dual"] = dual
    return base_summary


def parse_hhmmss(value: Any) -> int | None:
    """解析 'HH:MM:SS' / 'HH:MM' / 'HHMMSS' → 当日秒数；失败返回 None。"""
    s = str(value or "").strip()
    if not s:
        return None
    if s.isdigit() and len(s) in (5, 6):
        s = s.zfill(6)
        return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])
    parts = s.replace("：", ":").split(":")
    try:
        if len(parts) == 2:
            h, m = int(parts[0]), int(parts[1])
            sec = 0
        elif len(parts) >= 3:
            h, m, sec = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            return None
        if not (0 <= h < 24 and 0 <= m < 60 and 0 <= sec < 60):
            return None
        return h * 3600 + m * 60 + sec
    except (TypeError, ValueError):
        return None


def first_zt_bucket(ev: Mapping[str, Any]) -> str:
    sec = parse_hhmmss(ev.get("first_zt_time"))
    if sec is None:
        return "未知"
    if sec <= 9 * 3600 + 35 * 60:
        return "<=09:35"
    if sec <= 10 * 3600 + 30 * 60:
        return "09:35-10:30"
    if sec <= 13 * 3600 + 30 * 60:
        return "10:30-13:30"
    if sec < 14 * 3600:
        return "13:30-14:00"
    return ">=14:00"


def theme_overlap_for_day(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按东财 theme/hybk 统计同日同题材涨停家数。"""
    theme_hits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        code = str(r.get("code") or "")
        theme = str(r.get("theme") or "").strip()
        if not code or not theme:
            continue
        theme_hits[theme].add(code)
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        code = str(r.get("code") or "")
        theme = str(r.get("theme") or "").strip()
        n = len(theme_hits.get(theme, ())) if theme else 0
        out[code] = {
            "theme": theme,
            "theme_zt_n": n,
            "is_theme_mainline": n >= 3,
            "is_theme_isolated": (not theme) or n <= 1,
        }
    return out


def compute_theme_seal_ranks(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """同日同题材按首封时间升序排名（1=最早，含高度板）。

    用于识别「板块最先板」vs 后排补涨。无题材/无首封的代码不入榜。
    同一代码多行时取最早首封秒。
    """
    groups: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rows:
        theme = str(r.get("theme") or r.get("best_concept") or "").strip()
        code = str(r.get("code") or "")
        sec = parse_hhmmss(r.get("first_zt_time"))
        if not theme or not code or sec is None:
            continue
        prev = groups[theme].get(code)
        if prev is None or sec < prev:
            groups[theme][code] = sec
    out: dict[str, dict[str, Any]] = {}
    for theme, code_sec in groups.items():
        ordered = sorted(code_sec.items(), key=lambda kv: (kv[1], kv[0]))
        n = len(ordered)
        for rank, (code, sec) in enumerate(ordered, 1):
            out[code] = {
                "theme": theme,
                "theme_seal_rank": rank,
                "theme_seal_n": n,
                "theme_seal_sec": sec,
            }
    return out


def enrich_events_with_theme_seal_rank(
    events: Sequence[Mapping[str, Any]],
    em_by_date: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    *,
    early_max_rank: int = 2,
) -> list[dict[str, Any]]:
    """给事件打「题材内首封位次」。

    优先用全日东财涨停池（含连板高度）排名；缺池时回退到事件表自身。
    is_theme_early：theme_seal_rank <= early_max_rank。
    """
    rank_cache: dict[str, dict[str, dict[str, Any]]] = {}
    by_date_events: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ev in events:
        by_date_events[str(ev.get("date") or "")[:10]].append(ev)

    out: list[dict[str, Any]] = []
    max_rank = max(1, int(early_max_rank))
    for ev in events:
        row = dict(ev)
        d0 = str(row.get("date") or "")[:10]
        code = str(row.get("code") or "")
        if d0 not in rank_cache:
            pool: list[Mapping[str, Any]] = list((em_by_date or {}).get(d0) or [])
            if not pool:
                pool = list(by_date_events.get(d0) or [])
            rank_cache[d0] = compute_theme_seal_ranks(pool)
        info = rank_cache[d0].get(code) or {}
        rank = info.get("theme_seal_rank")
        row["theme_seal_rank"] = rank
        row["theme_seal_n"] = info.get("theme_seal_n")
        row["is_theme_early"] = bool(isinstance(rank, int) and 1 <= rank <= max_rank)
        row["is_theme_follower"] = bool(isinstance(rank, int) and rank > max_rank)
        out.append(row)
    return out


def enrich_events_with_em(
    events: Sequence[Mapping[str, Any]],
    em_by_date: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """用东财涨停池补首封/炸板/题材/封单；并重算题材主线标签。"""
    out: list[dict[str, Any]] = []
    theme_cache: dict[str, dict[str, dict[str, Any]]] = {}
    for ev in events:
        row = dict(ev)
        d0 = str(ev.get("date") or "")[:10]
        code = str(ev.get("code") or "")
        em_rows = list(em_by_date.get(d0) or [])
        if d0 not in theme_cache:
            theme_cache[d0] = theme_overlap_for_day(em_rows)
        em_map = {str(r.get("code")): r for r in em_rows}
        em = em_map.get(code) or {}
        th = theme_cache[d0].get(code) or {
            "theme": "",
            "theme_zt_n": 0,
            "is_theme_mainline": False,
            "is_theme_isolated": True,
        }
        row["first_zt_time"] = str(em.get("first_zt_time") or "")
        row["last_zt_time"] = str(em.get("last_zt_time") or "")
        row["break_count"] = _i(em.get("break_count"), default=-1)
        if em.get("break_count") in ("", None):
            row["break_count"] = None
        row["fde"] = _f(em.get("fde"))
        amt_wan = _f(row.get("amount_wan")) or _f(em.get("amount_wan"))
        if amt_wan is None and row.get("amount_wan") not in ("", None):
            amt_wan = _f(row.get("amount_wan"))
        fde = row["fde"]
        # fde、amount_wan 均为万元 → 封单/成交额
        if fde is not None and amt_wan is not None and amt_wan > 0:
            row["seal_ratio"] = round(float(fde) / float(amt_wan), 4)
        else:
            row["seal_ratio"] = None
        row["theme"] = th["theme"] or str(em.get("theme") or "")
        row["theme_zt_n"] = int(th["theme_zt_n"])
        row["is_theme_mainline"] = bool(th["is_theme_mainline"])
        row["is_theme_isolated"] = bool(th["is_theme_isolated"])
        row["em_enriched"] = bool(em)
        # 主线优先用题材；无题材时回退 GN 概念主线
        if row["theme"]:
            row["is_mainline"] = row["is_theme_mainline"]
            row["is_isolated"] = row["is_theme_isolated"]
            row["best_concept"] = row["theme"]
            row["concept_zt_n"] = row["theme_zt_n"]
        # 可交易：非一字、有东财富字段时优先
        row["tradeable"] = str(row.get("board_type") or "") != "一字板"
        out.append(row)
    return enrich_events_with_theme_seal_rank(out, em_by_date, early_max_rank=2)


def exclude_pass(
    ev: Mapping[str, Any],
    *,
    drop_isolated: bool = True,
    require_mainline: bool = True,
    drop_yizi: bool = True,
    drop_st: bool = True,
    boards: set[str] | None = None,
    mv_min: float | None = 10.0,
    mv_max: float | None = 200.0,
    emotion_allow: set[str] | None = None,
    max_first_zt_sec: int | None = 14 * 3600,
    max_break_count: int | None = 1,
    require_em: bool = False,
    prefer_theme_mainline: bool = True,
    require_mined_mainline: bool = False,
    max_theme_seal_rank: int | None = None,
    require_theme_early: bool = False,
    require_theme_climate: bool = False,
    require_day_climate: bool = True,
) -> tuple[bool, str]:
    """排除法：返回 (是否保留, 剔除原因)。"""
    if drop_st and (
        "ST" in str(ev.get("board") or "") or "ST" in str(ev.get("name") or "").upper()
    ):
        return False, "ST"
    if boards is not None and str(ev.get("board") or "") not in boards:
        return False, "board"
    if drop_yizi and str(ev.get("board_type") or "") == "一字板":
        return False, "一字板"
    if require_em and not bool(ev.get("em_enriched")):
        return False, "缺东财富字段"
    if require_theme_climate:
        if not bool(ev.get("climate_available")):
            return False, "缺题材气候"
        if require_day_climate and not bool(ev.get("day_climate_allow")):
            return False, "日交接退潮"
        if not bool(ev.get("theme_climate_allow")):
            gate = str(ev.get("theme_climate_gate") or "")
            if gate == "退潮/一日游":
                return False, "退潮/一日游"
            return False, "气候未确认"
    if require_mined_mainline:
        if not bool(ev.get("mined_mainline_available")):
            return False, "缺挖掘主线"
        if not bool(ev.get("in_mined_mainline")):
            return False, "非挖掘主线"
    if require_theme_early or max_theme_seal_rank is not None:
        rank = ev.get("theme_seal_rank")
        cap = int(max_theme_seal_rank) if max_theme_seal_rank is not None else 2
        if not isinstance(rank, int):
            return False, "缺题材位次"
        if rank > cap:
            return False, "题材补涨"
    if max_first_zt_sec is not None:
        sec = parse_hhmmss(ev.get("first_zt_time"))
        if sec is not None and sec >= max_first_zt_sec:
            return False, "尾盘板"
    if (
        max_break_count is not None
        and ev.get("break_count") is not None
        and _i(ev.get("break_count")) > max_break_count
    ):
        return False, "多开板"
    isolated = bool(
        ev.get("is_theme_isolated")
        if prefer_theme_mainline and ev.get("theme")
        else ev.get("is_isolated")
    )
    mainline = bool(
        ev.get("is_theme_mainline")
        if prefer_theme_mainline and ev.get("theme")
        else ev.get("is_mainline")
    )
    if drop_isolated and isolated:
        return False, "孤立"
    if require_mainline and not mainline:
        return False, "非主线"
    mv = _f(ev.get("float_mv_yi"))
    if mv is not None:
        if mv_min is not None and mv < mv_min:
            return False, "市值过小"
        if mv_max is not None and mv > mv_max:
            return False, "市值过大"
    allow = emotion_allow or {"主升", "震荡"}
    if str(ev.get("emotion_gate") or "") not in allow:
        return False, "情绪退潮"
    return True, ""


def apply_scheme_a(
    events: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """方案 A：排除法 + 主线 + 情绪门控。保留事件附加 keep/drop_reason。"""
    out: list[dict[str, Any]] = []
    for ev in events:
        row = dict(ev)
        ok, reason = exclude_pass(ev, **kwargs)
        row["scheme_a_keep"] = ok
        row["drop_reason"] = reason
        out.append(row)
    return out


def rate(rows: Sequence[Mapping[str, Any]], *, key: str = "promoted") -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "hits": 0, "rate": None}
    hits = sum(1 for r in rows if bool(r.get(key)))
    return {"n": n, "hits": hits, "rate": round(hits / n, 4)}


def stratify(
    events: Sequence[Mapping[str, Any]],
    field: str,
    *,
    buckets: Sequence[tuple[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按字段分层统计晋级率。

    buckets: [(label, predicate_or_value), ...]
      - value: 等值匹配
      - callable: 接受事件返回 bool
    若 buckets 为空，则按字段实际取值分组。
    """
    if buckets:
        out = []
        for label, pred in buckets:
            if callable(pred):
                subset = [e for e in events if pred(e)]
            else:
                subset = [e for e in events if e.get(field) == pred]
            st = rate(subset)
            out.append({"field": field, "bucket": label, **st})
        return out
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for e in events:
        groups[str(e.get(field))].append(e)
    return [
        {"field": field, "bucket": k, **rate(v)}
        for k, v in sorted(groups.items(), key=lambda kv: kv[0])
    ]


def amount_bucket(ev: Mapping[str, Any]) -> str:
    a = _f(ev.get("amount_wan"))
    if a is None:
        return "未知"
    yi = a / 1e4  # 万 → 亿
    if yi < 2:
        return "<2亿"
    if yi < 5:
        return "2-5亿"
    if yi < 10:
        return "5-10亿"
    if yi < 20:
        return "10-20亿"
    return ">=20亿"


def mv_bucket(ev: Mapping[str, Any]) -> str:
    mv = _f(ev.get("float_mv_yi"))
    if mv is None:
        return "未知"
    if mv < 20:
        return "<20亿"
    if mv < 50:
        return "20-50亿"
    if mv < 100:
        return "50-100亿"
    if mv < 200:
        return "100-200亿"
    return ">=200亿"


def concept_zt_bucket(ev: Mapping[str, Any]) -> str:
    n = _i(ev.get("concept_zt_n"))
    if n <= 1:
        return "1(孤立)"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    return ">=5"


def summarize_baseline(
    events: Sequence[Mapping[str, Any]],
    scheme_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """汇总基线 + 方案 A + 主要分层。"""
    base = rate(events)
    tradeable = [
        e
        for e in events
        if e.get("tradeable", str(e.get("board_type") or "") != "一字板")
    ]
    base_tradeable = rate(tradeable)
    kept = [r for r in (scheme_rows or []) if r.get("scheme_a_keep")]
    scheme = rate(kept)
    em_n = sum(1 for e in events if e.get("em_enriched"))
    drop_hist: dict[str, int] = defaultdict(int)
    for r in scheme_rows or []:
        if not r.get("scheme_a_keep"):
            drop_hist[str(r.get("drop_reason") or "其他")] += 1

    layers = {
        "emotion_gate": stratify(events, "emotion_gate"),
        "board": stratify(events, "board"),
        "board_type": stratify(events, "board_type"),
        "is_mainline": stratify(events, "is_mainline"),
        "first_zt_time": stratify(
            events,
            "first_zt_time",
            buckets=[
                ("<=09:35", lambda e: first_zt_bucket(e) == "<=09:35"),
                ("09:35-10:30", lambda e: first_zt_bucket(e) == "09:35-10:30"),
                ("10:30-13:30", lambda e: first_zt_bucket(e) == "10:30-13:30"),
                ("13:30-14:00", lambda e: first_zt_bucket(e) == "13:30-14:00"),
                (">=14:00", lambda e: first_zt_bucket(e) == ">=14:00"),
                ("未知", lambda e: first_zt_bucket(e) == "未知"),
            ],
        ),
        "break_count": stratify(
            events,
            "break_count",
            buckets=[
                ("0", lambda e: e.get("break_count") == 0),
                ("1", lambda e: e.get("break_count") == 1),
                (">=2", lambda e: _i(e.get("break_count"), -1) >= 2),
                ("未知", lambda e: e.get("break_count") is None),
            ],
        ),
        "concept_zt_n": stratify(
            events,
            "concept_zt_n",
            buckets=[
                ("1(孤立)", lambda e: concept_zt_bucket(e) == "1(孤立)"),
                ("2", lambda e: concept_zt_bucket(e) == "2"),
                ("3-4", lambda e: concept_zt_bucket(e) == "3-4"),
                (">=5", lambda e: concept_zt_bucket(e) == ">=5"),
            ],
        ),
        "theme_seal_rank": stratify(
            events,
            "theme_seal_rank",
            buckets=[
                ("1(最早)", lambda e: e.get("theme_seal_rank") == 1),
                ("2", lambda e: e.get("theme_seal_rank") == 2),
                (
                    "3-4",
                    lambda e: (
                        isinstance(e.get("theme_seal_rank"), int)
                        and 3 <= e["theme_seal_rank"] <= 4
                    ),
                ),
                (
                    ">=5",
                    lambda e: (
                        isinstance(e.get("theme_seal_rank"), int)
                        and e["theme_seal_rank"] >= 5
                    ),
                ),
                ("未知", lambda e: e.get("theme_seal_rank") is None),
            ],
        ),
        "open_vs_limit": stratify(
            events,
            "open_vs_limit",
            buckets=[
                (">=99%", lambda e: open_vs_limit_bucket(e) == ">=99%"),
                ("97-99%", lambda e: open_vs_limit_bucket(e) == "97-99%"),
                ("95-97%", lambda e: open_vs_limit_bucket(e) == "95-97%"),
                ("<95%", lambda e: open_vs_limit_bucket(e) == "<95%"),
                ("未知", lambda e: open_vs_limit_bucket(e) == "未知"),
            ],
        ),
        "next_open": stratify(
            events,
            "ret_open_pct",
            buckets=[
                ("强开>=+5%", lambda e: next_open_bucket(e) == "强开>=+5%"),
                ("平/弱正0~+5%", lambda e: next_open_bucket(e) == "平/弱正0~+5%"),
                ("弱开-3~0%", lambda e: next_open_bucket(e) == "弱开-3~0%"),
                ("砸开<-3%", lambda e: next_open_bucket(e) == "砸开<-3%"),
                ("未知", lambda e: next_open_bucket(e) == "未知"),
            ],
        ),
        "seal_ratio": stratify(
            events,
            "seal_ratio",
            buckets=[
                ("<5%勉强", lambda e: seal_ratio_bucket(e) == "<5%勉强"),
                ("5-10%强势", lambda e: seal_ratio_bucket(e) == "5-10%强势"),
                ("10-20%极强", lambda e: seal_ratio_bucket(e) == "10-20%极强"),
                (">=20%极端", lambda e: seal_ratio_bucket(e) == ">=20%极端"),
                ("未知", lambda e: seal_ratio_bucket(e) == "未知"),
            ],
        ),
        "amount": stratify(
            events,
            "amount_wan",
            buckets=[
                ("<2亿", lambda e: amount_bucket(e) == "<2亿"),
                ("2-5亿", lambda e: amount_bucket(e) == "2-5亿"),
                ("5-10亿", lambda e: amount_bucket(e) == "5-10亿"),
                ("10-20亿", lambda e: amount_bucket(e) == "10-20亿"),
                (">=20亿", lambda e: amount_bucket(e) == ">=20亿"),
                ("未知", lambda e: amount_bucket(e) == "未知"),
            ],
        ),
        "float_mv": stratify(
            events,
            "float_mv_yi",
            buckets=[
                ("<20亿", lambda e: mv_bucket(e) == "<20亿"),
                ("20-50亿", lambda e: mv_bucket(e) == "20-50亿"),
                ("50-100亿", lambda e: mv_bucket(e) == "50-100亿"),
                ("100-200亿", lambda e: mv_bucket(e) == "100-200亿"),
                (">=200亿", lambda e: mv_bucket(e) == ">=200亿"),
                ("未知", lambda e: mv_bucket(e) == "未知"),
            ],
        ),
    }

    # 情绪 × 主线交叉
    cross = []
    for gate in ("主升", "震荡", "退潮"):
        for ml, label in ((True, "主线"), (False, "非主线")):
            subset = [
                e
                for e in events
                if e.get("emotion_gate") == gate and bool(e.get("is_mainline")) == ml
            ]
            cross.append({"emotion_gate": gate, "mainline": label, **rate(subset)})

    return {
        "baseline": base,
        "baseline_tradeable": base_tradeable,
        "scheme_a": scheme,
        "scheme_a_lift_pp": (
            round((scheme["rate"] - base["rate"]) * 100, 2)
            if base.get("rate") is not None and scheme.get("rate") is not None
            else None
        ),
        "scheme_a_lift_vs_tradeable_pp": (
            round((scheme["rate"] - base_tradeable["rate"]) * 100, 2)
            if base_tradeable.get("rate") is not None and scheme.get("rate") is not None
            else None
        ),
        "em_enriched_n": em_n,
        "em_coverage": round(em_n / len(events), 4) if events else None,
        "drop_reasons": dict(sorted(drop_hist.items(), key=lambda kv: -kv[1])),
        "layers": layers,
        "emotion_x_mainline": cross,
        "n_events": len(events),
        "n_scheme_a": len(kept),
    }


def format_rate(st: Mapping[str, Any]) -> str:
    if st.get("rate") is None:
        return f"n={st.get('n', 0)} —"
    return f"n={st['n']}  hits={st['hits']}  rate={st['rate'] * 100:.1f}%"


def format_payoff(st: Mapping[str, Any]) -> str:
    if not st or st.get("n", 0) == 0 or st.get("mean_pct") is None:
        return f"n={st.get('n', 0) if st else 0} —"
    return (
        f"n={st['n']}  mean={st['mean_pct']:+.2f}%  "
        f"med={st['median_pct']:+.2f}%  win={st['win_rate'] * 100:.1f}%"
    )


def _append_dual_section(lines: list[str], dual: Mapping[str, Any]) -> None:
    lines += [
        "",
        "## 双目标：晋级率 × 可交易期望（打板→T+1）",
        "",
        "- 买入价：T 日涨停价；一字板不计可交易期望样本",
        "- 收益：`ret_close`=持有到 T+1 收盘；`ret_open`= T+1 开盘卖出",
        "- 资金确认：StockDB 主力净流入 / 当日成交额 ≥ 5%",
        "",
        "| 集合 | 晋级率 | 打板→收盘期望 | 打板→开盘期望 |",
        "|------|--------|----------------|----------------|",
    ]
    labels = (
        ("全样本", "all"),
        ("可交易", "tradeable"),
        ("方案A", "scheme_a"),
        ("资金确认", "fund_confirm"),
        ("资金未确认", "fund_reject"),
        ("方案A∩资金确认", "scheme_a_and_fund"),
        ("挖掘主线", "mined_mainline"),
        ("方案A∩挖掘主线", "scheme_a_and_mined"),
        ("方案A∩主线∩资金", "scheme_a_mined_and_fund"),
        ("题材最早板", "theme_early"),
        ("题材补涨", "theme_follower"),
        ("方案A∩最早板", "scheme_a_and_early"),
        ("主线∩最早板", "mined_and_early"),
        ("方案A∩主线∩最早", "scheme_a_mined_and_early"),
        ("气候确认", "climate_allow"),
        ("退潮/一日游", "climate_deny_fade"),
        ("方案A∩气候", "scheme_a_and_climate"),
        ("方案A∩气候∩最早", "scheme_a_climate_and_early"),
        ("T日开盘≥99%", "t_open_near_limit"),
        ("T+1开盘非弱", "t1_open_ok"),
        ("T+1开盘弱/砸", "t1_open_weak"),
    )
    for name, key in labels:
        block = dual.get(key) or {}
        pr = block.get("promote") or {}
        pc = block.get("payoff_close") or {}
        po = block.get("payoff_open") or {}
        pr_s = (
            f"{pr['rate'] * 100:.1f}% (n={pr.get('n', 0)})"
            if pr.get("rate") is not None
            else "—"
        )
        pc_s = (
            f"{pc['mean_pct']:+.2f}% / win {pc['win_rate'] * 100:.0f}% "
            f"(n={pc.get('n', 0)})"
            if pc.get("mean_pct") is not None
            else "—"
        )
        po_s = (
            f"{po['mean_pct']:+.2f}% / win {po['win_rate'] * 100:.0f}% "
            f"(n={po.get('n', 0)})"
            if po.get("mean_pct") is not None
            else "—"
        )
        lines.append(f"| {name} | {pr_s} | {pc_s} | {po_s} |")
    cov = dual.get("fund_coverage")
    if cov is not None:
        lines.append("")
        lines.append(f"StockDB 资金覆盖率：{cov * 100:.1f}%")
    ml_cov = dual.get("mined_mainline_coverage")
    ml_hit = dual.get("mined_mainline_hit_rate")
    if ml_cov is not None:
        lines.append(f"theme_daily 主线日覆盖：{ml_cov * 100:.1f}%")
    if ml_hit is not None:
        lines.append(f"首板命中挖掘主线：{ml_hit * 100:.1f}%")


def render_markdown_report(
    summary: Mapping[str, Any],
    *,
    title: str,
    window: str,
    source: str,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- 窗口：{window}",
        f"- 数据源：{source}",
        "- 口径：T 日 `lbts=1` → T+1 日同代码 `lbts>=2` 计晋级",
        "- 主线代理：同日同 GN 概念涨停家数 ≥ 3",
        "- 情绪门控：最高板≥5 且涨停≥40→主升；最高板≤2 或涨停<25→退潮；其余震荡",
        "",
        "## 基线 vs 方案 A",
        "",
        "| 集合 | 样本 | 晋级 | 晋级率 |",
        "|------|------|------|--------|",
    ]
    for name, key in (
        ("全样本首板", "baseline"),
        ("可交易首板(非一字)", "baseline_tradeable"),
        ("方案A保留", "scheme_a"),
    ):
        st = summary.get(key) or {}
        r = st.get("rate")
        r_s = f"{r * 100:.1f}%" if r is not None else "—"
        lines.append(f"| {name} | {st.get('n', 0)} | {st.get('hits', 0)} | {r_s} |")
    lift = summary.get("scheme_a_lift_pp")
    lift_t = summary.get("scheme_a_lift_vs_tradeable_pp")
    cov = summary.get("em_coverage")
    lines.append("")
    lines.append(
        f"方案 A 相对全样本提升：**{lift:+.2f} pp**"
        if lift is not None
        else "方案 A 相对全样本提升：—"
    )
    if lift_t is not None:
        lines.append(f"方案 A 相对可交易样本提升：**{lift_t:+.2f} pp**")
    if cov is not None:
        lines.append(
            f"东财富字段覆盖：{summary.get('em_enriched_n', 0)}"
            f"/{summary.get('n_events', 0)}（{cov * 100:.1f}%）"
        )
    drops = summary.get("drop_reasons") or {}
    if drops:
        lines += ["", "## 方案 A 剔除原因", "", "| 原因 | 数量 |", "|------|------|"]
        for k, v in drops.items():
            lines.append(f"| {k} | {v} |")

    lines += ["", "## 因子分层（全样本）", ""]
    layers = summary.get("layers") or {}
    for field, rows in layers.items():
        lines += [
            f"### {field}",
            "",
            "| 分档 | 样本 | 晋级 | 晋级率 |",
            "|------|------|------|--------|",
        ]
        for row in rows:
            r = row.get("rate")
            r_s = f"{r * 100:.1f}%" if r is not None else "—"
            lines.append(
                f"| {row.get('bucket')} | {row.get('n', 0)} | "
                f"{row.get('hits', 0)} | {r_s} |"
            )
        lines.append("")

    lines += [
        "## 情绪 × 主线交叉",
        "",
        "| 情绪 | 主线 | 样本 | 晋级 | 晋级率 |",
        "|------|------|------|------|--------|",
    ]
    for row in summary.get("emotion_x_mainline") or []:
        r = row.get("rate")
        r_s = f"{r * 100:.1f}%" if r is not None else "—"
        lines.append(
            f"| {row.get('emotion_gate')} | {row.get('mainline')} | "
            f"{row.get('n', 0)} | {row.get('hits', 0)} | {r_s} |"
        )
    dual = summary.get("dual")
    if dual:
        _append_dual_section(lines, dual)
    lines += [
        "",
        "## 说明",
        "",
        _OFFLINE_LIMIT_NOTE,
        "- 可交易期望为涨停价买入理论口径；一字板实际买不到，已从可交易样本剔除。",
        "- 本报告为研究回测，不构成投资建议。",
        "",
    ]
    return "\n".join(lines)
