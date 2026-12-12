"""生成近一月题材持续度网页（甘特 + 每日净流入 Top30 列表）。

用法：
  python scripts/theme_persistence_page.py
  python scripts/theme_persistence_page.py --n 30 --top-n 30
    --out outputs/theme_path_vote/theme_persistence_month.html
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402

OUT_DEFAULT = str(
    _REPO / "outputs" / "theme_path_vote" / "theme_persistence_month.html"
)


def _mean_day_score(day_scores: list, start: int, end: int) -> float | None:
    values = [
        float(day_scores[k])
        for k in range(start, end)
        if k < len(day_scores) and day_scores[k] is not None
    ]
    if not values:
        return None
    return round(sum(values) / max(1, len(values)), 1)


def _theme_to_page_row(t: dict, ds: list) -> dict:
    """持续度/asof Top 题材 → 页面行（含连续段）。"""
    present = t.get("present_hist") or []
    ranks = t.get("rank_hist") or []
    rank_deltas = t.get("rank_delta_hist") or []
    day_scores = t.get("day_score_hist") or []
    fund_confirms = t.get("fund_confirm_hist") or []
    nets = t.get("net_inflow_hist") or []
    segs = []
    i = 0
    while i < len(present):
        if not present[i]:
            i += 1
            continue
        j = i
        while j < len(present) and present[j]:
            j += 1
        rs = [ranks[k] for k in range(i, j)]
        seg_delta = None
        if len(rs) >= 2 and rs[0] is not None and rs[-1] is not None:
            seg_delta = int(rs[0]) - int(rs[-1])
        fund_pos = 0
        fund_n = 0
        for k in range(i, j):
            if k < len(nets) and nets[k] is not None:
                fund_n += 1
                if float(nets[k]) > 0:
                    fund_pos += 1
        segs.append(
            {
                "start": ds[i] if i < len(ds) else None,
                "end": ds[j - 1] if j - 1 < len(ds) else None,
                "start_i": i,
                "end_i": j - 1,
                "len": j - i,
                "ranks": rs,
                "rank_delta": seg_delta,
                "fund_pos_days": fund_pos,
                "fund_days": fund_n,
                "mean_day_score": _mean_day_score(day_scores, i, j),
            }
        )
        i = j
    trend = "flat"
    if segs and len(segs[-1]["ranks"]) >= 2:
        a, b = segs[-1]["ranks"][0], segs[-1]["ranks"][-1]
        if a is not None and b is not None:
            trend = "up" if b < a else ("down" if b > a else "flat")
    leader = (t.get("structure") or {}).get("leader") or {}
    return {
        "label": t.get("label"),
        "asof_rank": t.get("asof_rank"),
        "max_streak": t.get("max_streak"),
        "streak": t.get("streak"),
        "days_in_top": t.get("days_in_top"),
        "active": t.get("active"),
        "tag": t.get("tag"),
        "rank": t.get("rank"),
        "present_hist": present,
        "rank_hist": ranks,
        "rank_delta_hist": rank_deltas,
        "day_score_hist": day_scores,
        "fund_confirm_hist": fund_confirms,
        "segments": segs,
        "mean_turnover": t.get("mean_turnover"),
        "avg_turnover": t.get("avg_turnover"),
        "net_inflow": t.get("net_inflow"),
        "super_inflow": t.get("super_inflow"),
        "big_inflow": t.get("big_inflow"),
        "mid_inflow": t.get("mid_inflow"),
        "small_inflow": t.get("small_inflow"),
        "large_force_inflow": t.get("large_force_inflow"),
        "fund_hit": t.get("fund_hit"),
        "trend": trend,
        "lifecycle": t.get("lifecycle"),
        "lifecycle_zh": t.get("lifecycle_zh"),
        "turnover_role": t.get("turnover_role"),
        "turnover_role_zh": t.get("turnover_role_zh"),
        "board_source": t.get("board_source"),
        "wide_concept": t.get("wide_concept"),
        "leader_code": leader.get("code"),
        "leader_name": leader.get("name"),
        "leader_lbts": leader.get("lbts"),
        "structure_asof": t.get("structure_asof"),
        "net_inflow_hist": t.get("net_inflow_hist"),
        "large_force_hist": t.get("large_force_hist"),
        "super_inflow_hist": t.get("super_inflow_hist"),
        "big_inflow_hist": t.get("big_inflow_hist"),
        "mid_inflow_hist": t.get("mid_inflow_hist"),
        "small_inflow_hist": t.get("small_inflow_hist"),
        "fund_present_hist": t.get("fund_present_hist"),
        "fund_exact_hist": t.get("fund_exact_hist"),
        "fund_hit_days": t.get("fund_hit_days"),
        "sum_net_inflow": t.get("sum_net_inflow"),
        "mean_net_inflow": t.get("mean_net_inflow"),
        "sum_large_force": t.get("sum_large_force"),
        "mean_large_force": t.get("mean_large_force"),
        "sum_super_inflow": t.get("sum_super_inflow"),
        "sum_big_inflow": t.get("sum_big_inflow"),
        "sum_mid_inflow": t.get("sum_mid_inflow"),
        "sum_small_inflow": t.get("sum_small_inflow"),
        "fund_source_hist": t.get("fund_source_hist"),
        "fund_proxy_days": t.get("fund_proxy_days"),
        "fund_proxy_calibrate": t.get("fund_proxy_calibrate"),
        "persist_score": t.get("persist_score"),
        "persist_formula": t.get("persist_formula"),
        "continuity": t.get("continuity"),
        "rank_quality": t.get("rank_quality"),
        "momentum": t.get("momentum"),
        "fund_confirm": t.get("fund_confirm"),
        "zt_intensity": t.get("zt_intensity"),
        "gap_count": t.get("gap_count"),
        "coverage": t.get("coverage"),
        "mean_rank": t.get("mean_rank"),
        "best_rank": t.get("best_rank"),
        "rank_delta": t.get("rank_delta"),
        "fund_pos_days": t.get("fund_pos_days"),
        "fund_days": t.get("fund_days"),
        "fund_available": t.get("fund_available"),
        "fund_score": t.get("fund_score"),
        "fund_formula": t.get("fund_formula"),
        "fund_mag": t.get("fund_mag"),
        "fund_cons": t.get("fund_cons"),
        "fund_struct": t.get("fund_struct"),
        "fund_fmom": t.get("fund_fmom"),
        "fund_align": t.get("fund_align"),
        "fund_pos_streak": t.get("fund_pos_streak"),
        "fund_obs_n": t.get("fund_obs_n"),
        "fund_exact_n": t.get("fund_exact_n"),
        "fund_soft_n": t.get("fund_soft_n"),
        "fund_proxy_n": t.get("fund_proxy_n"),
        "net_delta_hist": t.get("net_delta_hist"),
        "fund_day_score_hist": t.get("fund_day_score_hist"),
        "sum_net_w": t.get("sum_net_w"),
        "mean_net_w": t.get("mean_net_w"),
        "row_mode": t.get("row_mode"),
        "continuation_verdict": t.get("continuation_verdict"),
        "continuation_score": t.get("continuation_score"),
        "continuation_reason": t.get("continuation_reason"),
        "continuation_formula": t.get("continuation_formula"),
    }


def _load_theme_panels(out: dict, gantt_rows: list, ds: list) -> list:
    try:
        from quant.analysis.theme_index_panel import build_theme_panels

        asof8 = str(out.get("trade_date") or "").replace("-", "")[:8]
        board = tr.load_industry_board(asof8) if asof8 else None
        return build_theme_panels(
            [r.get("label") for r in gantt_rows if r.get("label")],
            dates=ds,
            board=board,
            top_k=5,
        )
    except Exception:
        return []


def _build_payload(
    *,
    date: str | None,
    n: int,
    top_n: int,
    calendar_days: int | None = 30,
) -> dict:
    # 默认 asof 由 get_theme_persistence 内 _prefer_ladder_asof_with_fund 决定
    # （优先「天梯∩东财资金」最近日）；显式 --date 仍直传
    # 默认按 asof 回溯 calendar_days 个自然日，窗内只保留交易日
    out = tr.get_theme_persistence(
        date=date, n=n, top_n=top_n, calendar_days=calendar_days
    )
    ds = out.get("dates") or []
    rows = [_theme_to_page_row(t, ds) for t in (out.get("themes") or [])[:top_n]]
    # 持续度表：综合分排序
    rows.sort(
        key=lambda r: (
            -float(r.get("persist_score") or 0),
            -int(r.get("max_streak") or 0),
            -int(r.get("days_in_top") or 0),
            0 if r.get("active") else 1,
            r.get("label") or "",
        )
    )
    # 甘特：asof 日 TopN 题材 × 窗内全市场名次（按当日名次 1..N）
    asof_src = out.get("asof_top_themes") or []
    gantt_rows = [_theme_to_page_row(t, ds) for t in asof_src[:top_n]]
    gantt_rows.sort(key=lambda r: int(r.get("asof_rank") or r.get("rank") or 999))
    # 原「连续区间明细」→ Top30 题材指数走势 + 分型评分≥题材个股分(中位数) 前5
    theme_panels = _load_theme_panels(out, gantt_rows, ds)
    main = out.get("mainline") or {}
    fund = out.get("fund") or {}
    # 可供切换的天梯交易日（旧→新）；保证当前 asof 一定在列表中
    available = list(tr.list_ladder_dates(limit=120))
    asof = str(out.get("trade_date") or "").replace("-", "")[:8]
    if asof and asof not in available:
        available = sorted(set(available + [asof]))
    # 每日净流入独立重排 TopN（与持续度题材集合无关）
    fund_top_n = max(top_n, 30)
    # 日榜仍以概念资金为主；若某日仅有行业快照则并入以免空窗
    daily_fund_top = tr.build_daily_fund_top_lists(
        ds,
        top_n=fund_top_n,
        fund_by_date=tr._load_sector_fund_history(),
        soft_days=3,
    )
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trade_date": out.get("trade_date"),
        "n": out.get("n"),
        "requested_n": out.get("requested_n") or n,
        "calendar_days": out.get("calendar_days")
        if out.get("calendar_days") is not None
        else calendar_days,
        "top_n": top_n,
        "fund_top_n": fund_top_n,
        "dates": ds,
        "available_dates": available,
        "daily_fund_top": daily_fund_top,
        "fund": fund,
        "fund_hist": fund.get("hist") or {},
        "fund_coverage_note": out.get("fund_coverage_note"),
        "market": out.get("market"),
        "mainline": {
            "label": (
                (main.get("primary") or {}).get("label")
                or (out.get("active_leader") or {}).get("label")
            ),
            "lifecycle_zh": main.get("lifecycle_zh"),
            "leader": main.get("leader"),
            "universe_tradeable": main.get("universe_tradeable"),
        },
        "strongest": (out.get("strongest") or {}).get("label"),
        "active_leader": (out.get("active_leader") or {}).get("label"),
        "degraded": out.get("degraded"),
        "degraded_reason": out.get("degraded_reason"),
        "rows": rows,
        "gantt_rows": gantt_rows,
        "theme_panels": theme_panels,
        "rotation_stage": out.get("rotation_stage") or {},
        "asof_board_source": out.get("asof_board_source"),
        "industry_board_days": out.get("industry_board_days"),
        "theme_daily_dir": out.get("theme_daily_dir"),
        "api_origin": os.environ.get("VIBE_API_ORIGIN", "").rstrip("/"),
    }


HTML_TMPL = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")


def write_persistence_page(
    *,
    date: str | None = None,
    n: int = 30,
    top_n: int = 30,
    calendar_days: int | None = 30,
    out: str | None = None,
) -> dict:
    """生成 HTML+JSON，供 CLI / HTTP 共用。

    默认 calendar_days=30：asof 起前 30 个自然日内的交易日（自动跳过非交易日）。
    """
    out_path = Path(out or OUT_DEFAULT)
    payload = _build_payload(date=date, n=n, top_n=top_n, calendar_days=calendar_days)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_path.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    # indent=2：避免整页挤成一行导致编辑器/简易预览打不开
    data_js = json.dumps(payload, ensure_ascii=False, indent=2).replace("</", "<\\/")
    html = HTML_TMPL.replace("__DATA__", data_js)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(html)
    return {
        "ok": True,
        "out": str(out_path),
        "json": str(json_path),
        "trade_date": payload.get("trade_date"),
        "n": payload.get("n"),
        "dates": (
            f"{(payload.get('dates') or ['?'])[0]} → "
            f"{(payload.get('dates') or ['?'])[-1]}"
        ),
        "asof_board_source": payload.get("asof_board_source"),
        "industry_board_days": payload.get("industry_board_days"),
        "gantt_top": [r["label"] for r in payload.get("gantt_rows") or []],
        "top": [r["label"] for r in payload.get("rows") or []],
        "payload": payload,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="生成题材持续度甘特网页")
    ap.add_argument("--date", default=None)
    ap.add_argument(
        "--n",
        type=int,
        default=30,
        help="回看交易日数（仅当未用 --calendar-days 时生效）",
    )
    ap.add_argument(
        "--calendar-days",
        type=int,
        default=30,
        help="asof 起回溯自然日数，窗内只保留交易日（默认 30；0=改用 --n 交易日窗）",
    )
    ap.add_argument(
        "--top-n", type=int, default=30, help="持续度跟踪题材数；净流入日榜至少 30"
    )
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    cal = None if int(args.calendar_days or 0) <= 0 else int(args.calendar_days)

    result = write_persistence_page(
        date=args.date,
        n=args.n,
        top_n=args.top_n,
        calendar_days=cal,
        out=args.out,
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "payload"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
