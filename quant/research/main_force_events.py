"""主力行为全年事件研究（研究证据，≠交易回测/买卖建议）。

三轨对照：
- track_pv：仅价量日线
- track_fund：价量 + 资金/换手修正
- track_full：价量 + 资金/换手 + chip_model 修正

产出逐日快照与事件行，供周检汇总。intent_flag 恒为 NOT_REAL_INTENT。
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from quant.analysis.main_force_behavior import (
    INTENT_FLAG,
    RULE_VERSION,
    VERSION,
    analyze_capital_flow,
    analyze_chip_model,
    analyze_context,
    analyze_timeframe,
    analyze_turnover_chip,
    apply_layer_adjustments,
)

DEFAULT_CODES = ("600519", "300750", "688981", "000001", "601318", "300274")
FORWARD_HORIZONS = (1, 5, 10, 20)
MIN_HISTORY = 40
CHIP_WINDOW = 120
FUND_WINDOW = 15


def _day8(value: Any) -> str:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return digits[:8] if len(digits) >= 8 else ""


def _close(bar: dict[str, Any]) -> float:
    try:
        return float(bar.get("close") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def forward_returns(
    closes: Sequence[float],
    i: int,
    horizons: Sequence[int] = FORWARD_HORIZONS,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    c0 = closes[i] if 0 <= i < len(closes) else 0.0
    for h in horizons:
        key = f"r_{h}"
        j = i + h
        if c0 <= 0 or j >= len(closes) or closes[j] <= 0:
            out[key] = None
        else:
            out[key] = round(closes[j] / c0 - 1.0, 6)
    return out


def _quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    pos = (len(ys) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    frac = pos - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def summarize_returns(rows: Sequence[dict[str, Any]], key: str = "r_5") -> dict[str, Any]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "p25": round(_quantile(vals, 0.25) or 0.0, 6),
        "p75": round(_quantile(vals, 0.75) or 0.0, 6),
    }


def detect_events(snap: dict[str, Any]) -> list[str]:
    """按当日快照打事件标签（可多标）。"""
    tags: list[str] = []
    capital = snap.get("capital") or {}
    turnover = snap.get("turnover") or {}
    chip = snap.get("chip_model") or {}
    tracks = snap.get("tracks") or {}

    if capital.get("price_fund_div") == "price_up_fund_out":
        tags.append("E_fund_div_up")
    mrs = capital.get("mrs_proxy")
    try:
        mrs_f = float(mrs) if mrs is not None else float("nan")
    except (TypeError, ValueError):
        mrs_f = float("nan")
    if mrs_f == mrs_f and mrs_f >= 3.0 and str(tracks.get("track_pv") or "") in (
        "加仓", "观望", "洗盘", "拉升",
    ):
        tags.append("E_mrs_strong")

    climax = bool(turnover.get("climax_turnover"))
    close_loc = turnover.get("close_loc")
    try:
        cl = float(close_loc) if close_loc is not None else float("nan")
    except (TypeError, ValueError):
        cl = float("nan")
    if climax and cl == cl and cl <= 0.45:
        tags.append("E_climax_weak_close")

    slope = chip.get("slope_pct")
    try:
        slope_f = float(slope) if slope is not None else float("nan")
    except (TypeError, ValueError):
        slope_f = float("nan")
    if slope_f == slope_f and slope_f >= 0.02:
        tags.append("E_peak_climb")
    if chip.get("phase") == "wash":
        tags.append("E_phase_wash")
    if chip.get("phase") == "distribute":
        tags.append("E_phase_distribute")

    if snap.get("conflict_class"):
        tags.append("E_conflict")

    # 三轨分歧
    tvs = {tracks.get("track_pv"), tracks.get("track_fund"), tracks.get("track_full")}
    tvs.discard(None)
    tvs.discard("")
    if len(tvs) >= 2:
        tags.append("E_track_diverge")
    return tags


def analyze_day_snapshot(
    day_bars: list[dict[str, Any]],
    *,
    fund_rows: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """单日（截至当日）三轨快照；不做分钟/微观（全年研究默认日频）。"""
    if len(day_bars) < 12:
        return {"status": "insufficient"}
    window = day_bars[-60:] if len(day_bars) > 60 else day_bars
    chip_bars = day_bars[-CHIP_WINDOW:] if len(day_bars) > CHIP_WINDOW else day_bars
    pv = analyze_timeframe(window, tf="1d")
    if pv.get("status") != "ok":
        return {"status": "insufficient", "pv": pv}
    primary_pv = str(pv.get("behavior") or "观望")
    conf_pv = str(pv.get("confidence") or "低")

    funds = list(fund_rows or [])[-FUND_WINDOW:]
    capital = analyze_capital_flow(funds, day_bars=window)
    turnover = analyze_turnover_chip(window)
    ctx_layer = analyze_context(window, context=dict(context or {}))
    chip_model = analyze_chip_model(chip_bars)

    b_fund, c_fund, adj_fund = apply_layer_adjustments(
        primary_pv,
        conf_pv,
        capital=capital,
        turnover=turnover,
        context=ctx_layer,
        microstructure={"status": "skipped"},
    )
    b_full, c_full, adj_full = apply_layer_adjustments(
        primary_pv,
        conf_pv,
        capital=capital,
        turnover=turnover,
        context=ctx_layer,
        microstructure={"status": "skipped"},
        chip_model=chip_model,
    )
    # 简易冲突：价量与 full 轨不一致
    conflict_class = None
    conflict_note = ""
    if primary_pv != b_full and primary_pv != "观望" and b_full != "观望":
        conflict_class = "pv_vs_full"
        conflict_note = f"价量{primary_pv} vs 全层{b_full}"

    asof = str(window[-1].get("date") or window[-1].get("datetime") or "")
    return {
        "status": "ok",
        "asof": asof,
        "asof8": _day8(asof),
        "tracks": {
            "track_pv": primary_pv,
            "track_fund": b_fund,
            "track_full": b_full,
        },
        "confidence": {
            "track_pv": conf_pv,
            "track_fund": c_fund,
            "track_full": c_full,
        },
        "capital": {
            "status": capital.get("status"),
            "mrs_proxy": capital.get("mrs_proxy"),
            "price_fund_div": capital.get("price_fund_div"),
            "main_pos_streak": capital.get("main_pos_streak"),
            "fund_accel": capital.get("fund_accel"),
        },
        "turnover": {
            "status": turnover.get("status"),
            "climax_turnover": turnover.get("climax_turnover"),
            "close_loc": turnover.get("close_loc"),
            "amt_price_div": turnover.get("amt_price_div"),
            "dry_up": turnover.get("dry_up"),
        },
        "chip_model": {
            "status": chip_model.get("status"),
            "source": chip_model.get("source"),
            "phase": chip_model.get("phase"),
            "slope_pct": chip_model.get("slope_pct"),
            "net_up": chip_model.get("net_up"),
            "profit_ratio": chip_model.get("profit_ratio"),
        },
        "adjustment_rules_fund": [a.get("rule") for a in adj_fund],
        "adjustment_rules_full": [a.get("rule") for a in adj_full],
        "conflict_class": conflict_class,
        "conflict_note": conflict_note,
        "intent_flag": INTENT_FLAG,
        "version": VERSION,
        "rule_version": RULE_VERSION,
    }


def walk_symbol_events(
    code: str,
    day_bars: list[dict[str, Any]],
    fund_rows: list[dict[str, Any]] | None = None,
    *,
    lookback_trading_days: int = 252,
    min_history: int = MIN_HISTORY,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对单票日K做滚动事件研究，返回 snapshots/events/coverage。"""
    code6 = "".join(ch for ch in str(code) if ch.isdigit())[-6:]
    bars = [dict(b) for b in day_bars if isinstance(b, dict)]
    bars.sort(key=lambda b: _day8(b.get("date") or b.get("datetime")))
    funds = [dict(r) for r in list(fund_rows or []) if isinstance(r, dict)]
    funds.sort(key=lambda r: _day8(r.get("trade_date") or r.get("date")))

    if len(bars) < min_history + max(FORWARD_HORIZONS) + 1:
        return {
            "ok": False,
            "code": code6,
            "error": "insufficient_bars",
            "n_bars": len(bars),
            "intent_flag": INTENT_FLAG,
        }

    closes = [_close(b) for b in bars]
    # 评估窗：末端 lookback，且为前瞻留空
    last_eval = len(bars) - max(FORWARD_HORIZONS) - 1
    first_eval = max(min_history - 1, last_eval - lookback_trading_days + 1)
    if first_eval > last_eval:
        return {
            "ok": False,
            "code": code6,
            "error": "eval_window_empty",
            "n_bars": len(bars),
            "intent_flag": INTENT_FLAG,
        }

    fund_by_day: dict[str, dict[str, Any]] = {}
    for fr in funds:
        d8 = _day8(fr.get("trade_date") or fr.get("date"))
        if d8:
            fund_by_day[d8] = fr

    snapshots: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    label_counter: Counter[str] = Counter()
    fund_hit = 0
    chip_ok = 0

    for i in range(first_eval, last_eval + 1):
        asof8 = _day8(bars[i].get("date") or bars[i].get("datetime"))
        hist = bars[: i + 1]
        funds_cut = [fund_by_day[d] for d in sorted(fund_by_day) if d <= asof8]
        snap = analyze_day_snapshot(hist, fund_rows=funds_cut, context=context)
        if snap.get("status") != "ok":
            continue
        rets = forward_returns(closes, i)
        snap.update(rets)
        snap["code"] = code6
        snap["bar_index"] = i
        snapshots.append(snap)
        label_counter[str((snap.get("tracks") or {}).get("track_full") or "观望")] += 1
        if (snap.get("capital") or {}).get("status") == "ok":
            fund_hit += 1
        if (snap.get("chip_model") or {}).get("status") == "ok":
            chip_ok += 1
        for tag in detect_events(snap):
            events.append({
                "code": code6,
                "date": snap.get("asof"),
                "asof8": asof8,
                "event": tag,
                "track_pv": (snap.get("tracks") or {}).get("track_pv"),
                "track_fund": (snap.get("tracks") or {}).get("track_fund"),
                "track_full": (snap.get("tracks") or {}).get("track_full"),
                "conflict_class": snap.get("conflict_class"),
                "chip_phase": (snap.get("chip_model") or {}).get("phase"),
                "mrs_proxy": (snap.get("capital") or {}).get("mrs_proxy"),
                **rets,
                "intent_flag": INTENT_FLAG,
                "rule_version": RULE_VERSION,
                "version": VERSION,
            })

    n = len(snapshots)
    coverage = {
        "n_eval_days": n,
        "n_bars_total": len(bars),
        "fund_align_rate": round(fund_hit / n, 4) if n else 0.0,
        "chip_model_ok_rate": round(chip_ok / n, 4) if n else 0.0,
        "label_counts": dict(label_counter),
        "first_asof": snapshots[0].get("asof") if snapshots else None,
        "last_asof": snapshots[-1].get("asof") if snapshots else None,
    }
    event_stats: dict[str, Any] = {}
    by_event: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_event.setdefault(str(ev["event"]), []).append(ev)
    for name, rows in sorted(by_event.items()):
        event_stats[name] = {
            "n": len(rows),
            "r_5": summarize_returns(rows, "r_5"),
            "r_20": summarize_returns(rows, "r_20"),
        }

    return {
        "ok": n > 0,
        "code": code6,
        "coverage": coverage,
        "event_stats": event_stats,
        "events": events,
        "snapshots": snapshots,
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "intent_flag": INTENT_FLAG,
        "disclaimer": "研究事件收益分布≠交易建议；chip_model=CYQ 概率模型",
    }


def load_symbol_day_fund(
    code: str,
    *,
    stockdb_home: str | None = None,
    calendar_lookback_days: int = 420,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """从本地 StockDB 拉日K+资金；失败返回空列表 + preflight。"""
    from quant.data.providers.stockdb_local import (
        preflight,
        read_moneyflow_days,
        read_stockdb_bars,
    )

    ready = preflight(home=stockdb_home)
    if not ready.get("ok"):
        return [], [], ready
    start = (date.today() - timedelta(days=calendar_lookback_days)).strftime("%Y%m%d")
    try:
        day_bars = read_stockdb_bars(
            code, frequency="1d", start=start, end="N", fq="qfq", home=stockdb_home,
        )
    except Exception as exc:
        ready = dict(ready)
        ready["error"] = str(exc)
        return [], [], ready
    dates = [str(b.get("date") or "") for b in day_bars]
    try:
        funds = read_moneyflow_days(code, dates, home=stockdb_home)
    except Exception:
        funds = []
    return day_bars, funds, ready


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def iso_week_tag(when: date | None = None) -> str:
    d = when or date.today()
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def _asof_stale_days(asof: str, *, today: date | None = None) -> int | None:
    """日历日差；解析失败返回 None。"""
    d8 = "".join(ch for ch in str(asof or "") if ch.isdigit())[:8]
    if len(d8) != 8:
        return None
    try:
        asof_d = date(int(d8[:4]), int(d8[4:6]), int(d8[6:8]))
    except ValueError:
        return None
    return ((today or date.today()) - asof_d).days


def build_track_contrast(snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """三轨对照：一致日 / 资金改写日 / chip 再改写日 的前瞻收益。"""
    agree: list[dict[str, Any]] = []
    fund_changed: list[dict[str, Any]] = []
    full_changed: list[dict[str, Any]] = []
    by_full_label: dict[str, list[dict[str, Any]]] = {}

    for raw in snapshots:
        tracks = raw.get("tracks") if isinstance(raw.get("tracks"), dict) else {}
        # 兼容精简快照：tracks 已在顶层展开
        if not tracks and (raw.get("track_pv") or raw.get("track_full")):
            tracks = {
                "track_pv": raw.get("track_pv"),
                "track_fund": raw.get("track_fund"),
                "track_full": raw.get("track_full"),
            }
        pv = str(tracks.get("track_pv") or "")
        fund = str(tracks.get("track_fund") or "")
        full = str(tracks.get("track_full") or "")
        row = {
            "r_5": raw.get("r_5"),
            "r_20": raw.get("r_20"),
            "track_pv": pv,
            "track_fund": fund,
            "track_full": full,
        }
        if full:
            by_full_label.setdefault(full, []).append(row)
        if pv and fund and full and pv == fund == full:
            agree.append(row)
        elif pv and fund and pv != fund:
            fund_changed.append(row)
        if fund and full and fund != full:
            full_changed.append(row)

    return {
        "agree_all_tracks": {
            "n": len(agree),
            "r_5": summarize_returns(agree, "r_5"),
            "r_20": summarize_returns(agree, "r_20"),
        },
        "fund_rewrote_pv": {
            "n": len(fund_changed),
            "r_5": summarize_returns(fund_changed, "r_5"),
            "r_20": summarize_returns(fund_changed, "r_20"),
        },
        "chip_rewrote_fund": {
            "n": len(full_changed),
            "r_5": summarize_returns(full_changed, "r_5"),
            "r_20": summarize_returns(full_changed, "r_20"),
        },
        "by_track_full_label": {
            lab: {
                "n": len(rows),
                "r_5": summarize_returns(rows, "r_5"),
                "r_20": summarize_returns(rows, "r_20"),
            }
            for lab, rows in sorted(by_full_label.items(), key=lambda kv: -len(kv[1]))
        },
    }


def build_weekly_report(
    symbol_results: Sequence[dict[str, Any]],
    *,
    week_tag: str | None = None,
    prev_report: dict[str, Any] | None = None,
    stale_asof_days: int = 7,
) -> dict[str, Any]:
    """汇总多票事件结果为周报结构；缺必含项则 incomplete。"""
    week = week_tag or iso_week_tag()
    coverage_rows = []
    label_all: Counter[str] = Counter()
    event_pool: dict[str, list[dict[str, Any]]] = {}
    conflicts: list[dict[str, Any]] = []
    incomplete_reasons: list[str] = []
    all_snaps: list[dict[str, Any]] = []
    warnings: list[str] = []

    for res in symbol_results:
        code = str(res.get("code") or "")
        cov = res.get("coverage") or {}
        coverage_rows.append({
            "code": code,
            "n_eval_days": cov.get("n_eval_days"),
            "fund_align_rate": cov.get("fund_align_rate"),
            "chip_model_ok_rate": cov.get("chip_model_ok_rate"),
            "first_asof": cov.get("first_asof"),
            "last_asof": cov.get("last_asof"),
            "ok": bool(res.get("ok")),
        })
        for k, v in dict(cov.get("label_counts") or {}).items():
            label_all[str(k)] += int(v)
        for ev in res.get("events") or []:
            event_pool.setdefault(str(ev.get("event")), []).append(ev)
            if ev.get("event") == "E_conflict":
                conflicts.append(ev)
        for snap in res.get("snapshots") or []:
            if isinstance(snap, dict):
                all_snaps.append(snap)

    event_table = {
        name: {
            "n": len(rows),
            "r_5": summarize_returns(rows, "r_5"),
            "r_20": summarize_returns(rows, "r_20"),
        }
        for name, rows in sorted(event_pool.items())
    }
    conflicts_sorted = sorted(
        conflicts,
        key=lambda r: abs(float(r["r_5"])) if r.get("r_5") is not None else -1,
        reverse=True,
    )[:10]

    data_asof = max(
        (str(c.get("last_asof") or "") for c in coverage_rows),
        default="",
    )
    fingerprint = {
        "engine_version": VERSION,
        "rule_version": RULE_VERSION,
        "intent_flag": INTENT_FLAG,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "week": week,
        "data_asof": data_asof,
    }

    lag = _asof_stale_days(data_asof)
    if lag is not None and lag > stale_asof_days:
        warnings.append(
            f"data_asof_stale:{lag}d（末评估日 {data_asof}；请运行「数据更新.exe」后重跑事件库）"
        )

    track_contrast = build_track_contrast(all_snaps) if all_snaps else {}

    required_ok = True
    if not coverage_rows:
        required_ok = False
        incomplete_reasons.append("missing_coverage")
    if not event_table:
        incomplete_reasons.append("no_events")
    if not fingerprint.get("rule_version"):
        required_ok = False
        incomplete_reasons.append("missing_rule_version")
    if all_snaps and not track_contrast:
        incomplete_reasons.append("missing_track_contrast")
    if not all_snaps:
        warnings.append("no_snapshots_for_track_contrast")

    threshold_change = None
    if prev_report and isinstance(prev_report, dict):
        prev_fp = prev_report.get("fingerprint") or {}
        if prev_fp.get("rule_version") != fingerprint["rule_version"]:
            threshold_change = {
                "from": prev_fp.get("rule_version"),
                "to": fingerprint["rule_version"],
                "note": "规则版本变更，须人工核对，禁止为抬周报静默改阈值",
            }

    status = "ok" if required_ok and not incomplete_reasons else "incomplete"
    report = {
        "status": status,
        "incomplete_reasons": incomplete_reasons,
        "warnings": warnings,
        "fingerprint": fingerprint,
        "coverage": coverage_rows,
        "label_spectrum": dict(label_all),
        "event_table": event_table,
        "track_contrast": track_contrast,
        "conflicts_top": [
            {
                "code": c.get("code"),
                "date": c.get("date"),
                "conflict_class": c.get("conflict_class"),
                "track_pv": c.get("track_pv"),
                "track_full": c.get("track_full"),
                "r_5": c.get("r_5"),
            }
            for c in conflicts_sorted
        ],
        "threshold_change": threshold_change,
        "disclaimer": (
            "研究周报：事件前瞻收益分布仅供校准证据链；"
            "NOT_REAL_INTENT；禁止解读为买卖指令或策略胜率产品化"
        ),
    }
    return report


def render_weekly_markdown(report: dict[str, Any]) -> str:
    fp = report.get("fingerprint") or {}
    lines = [
        f"# 主力行为研究周报 {fp.get('week')}",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 引擎：`{fp.get('engine_version')}` / `{fp.get('rule_version')}`",
        f"- 数据 asof：`{fp.get('data_asof')}`",
        f"- 生成：`{fp.get('generated_at')}`",
        f"- 意图：`{fp.get('intent_flag')}`",
        "",
        "## 1. 覆盖",
        "",
        "| 代码 | 评估日 | 资金对齐 | chip_model | 区间 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report.get("coverage") or []:
        lines.append(
            f"| {row.get('code')} | {row.get('n_eval_days')} | "
            f"{row.get('fund_align_rate')} | {row.get('chip_model_ok_rate')} | "
            f"{row.get('first_asof')}→{row.get('last_asof')} |"
        )
    warns = report.get("warnings") or []
    if warns:
        lines += ["", "## 告警", ""]
        for w in warns:
            lines.append(f"- ⚠ {w}")
    lines += ["", "## 2. 标签谱（track_full）", ""]
    for k, v in sorted((report.get("label_spectrum") or {}).items(), key=lambda kv: -kv[1]):
        lines.append(f"- {k}: {v}")
    lines += ["", "## 3. 事件表", ""]
    lines.append("| 事件 | n | r5均值 | r5中位 | r20均值 | r20中位 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, st in (report.get("event_table") or {}).items():
        r5 = st.get("r_5") or {}
        r20 = st.get("r_20") or {}
        lines.append(
            f"| {name} | {st.get('n')} | {r5.get('mean')} | {r5.get('median')} | "
            f"{r20.get('mean')} | {r20.get('median')} |"
        )
    tc = report.get("track_contrast") or {}
    lines += ["", "## 4. 三轨对照（价量 / +资金 / +chip_model）", ""]
    if not tc:
        lines.append("（无快照，无法对照）")
    else:
        lines.append("| 子集 | n | r5均值 | r5中位 | r20均值 | r20中位 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key, title in (
            ("agree_all_tracks", "三轨一致"),
            ("fund_rewrote_pv", "资金改写价量"),
            ("chip_rewrote_fund", "chip改写资金轨"),
        ):
            st = tc.get(key) or {}
            r5 = st.get("r_5") or {}
            r20 = st.get("r_20") or {}
            lines.append(
                f"| {title} | {st.get('n')} | {r5.get('mean')} | {r5.get('median')} | "
                f"{r20.get('mean')} | {r20.get('median')} |"
            )
        lines += ["", "### track_full 分标签 r5", ""]
        for lab, st in (tc.get("by_track_full_label") or {}).items():
            r5 = st.get("r_5") or {}
            lines.append(
                f"- {lab}: n={st.get('n')} mean={r5.get('mean')} median={r5.get('median')}"
            )
    lines += ["", "## 5. 冲突日 Top", ""]
    tops = report.get("conflicts_top") or []
    if not tops:
        lines.append("（无）")
    else:
        for c in tops:
            lines.append(
                f"- {c.get('code')} {c.get('date')} {c.get('conflict_class')} "
                f"pv={c.get('track_pv')} full={c.get('track_full')} r5={c.get('r_5')}"
            )
    chg = report.get("threshold_change")
    lines += ["", "## 6. 阈值变更", ""]
    if chg:
        lines.append(
            f"- 指纹：{chg.get('from')} → {chg.get('to')}：{chg.get('note')}"
        )
    else:
        lines.append("- 指纹：相对上周无 rule_version 变化")
    latest = report.get("threshold_changelog_latest") or []
    if latest:
        lines.append("- 登记簿近条：")
        for e in latest:
            lines.append(
                f"  - {e.get('date')}: {e.get('from_rule_version') or '—'} → "
                f"{e.get('to_rule_version') or '—'} | {e.get('summary')}"
            )
    if report.get("threshold_numeric_change_alert"):
        lines.append("- ⚠ 近条含 numeric 阈值变更，须人工核对登记簿")
    if report.get("incomplete_reasons"):
        lines += ["", "## 缺口", ""]
        for r in report["incomplete_reasons"]:
            lines.append(f"- {r}")
    lines += ["", "## 免责", "", str(report.get("disclaimer") or ""), ""]
    return "\n".join(lines)


__all__ = [
    "DEFAULT_CODES",
    "INTENT_FLAG",
    "RULE_VERSION",
    "VERSION",
    "analyze_day_snapshot",
    "build_track_contrast",
    "build_weekly_report",
    "detect_events",
    "forward_returns",
    "iso_week_tag",
    "load_symbol_day_fund",
    "render_weekly_markdown",
    "summarize_returns",
    "walk_symbol_events",
    "write_jsonl",
]
