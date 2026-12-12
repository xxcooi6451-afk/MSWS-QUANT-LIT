#!/usr/bin/env python3
"""一进二双目标：晋级率 × StockDB 资金确认下的可交易期望。

用法：
  python scripts/yijiner_dual_objective.py --from-date 20261104 --to-date 20261126
  python scripts/yijiner_dual_objective.py --from-date 20261104 --to-date 20261126 \\
      --stockdb-home "D:/数据库/stockdb" --opt-early-mv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.stockdb_fund_flow import (  # noqa: E402
    StockDBFundFlowError,
    fetch_stockdb_moneyflow,
    normalize_stockdb_rows,
)
from quant.analysis.yijiner_promote import (  # noqa: E402
    apply_scheme_a,
    attach_payoff_from_bars,
    build_promote_events,
    build_theme_climate_by_date,
    enrich_events_with_em,
    enrich_events_with_fund,
    enrich_events_with_mined_mainline,
    enrich_events_with_theme_climate,
    enrich_events_with_theme_seal_rank,
    format_payoff,
    format_rate,
    index_ladder_by_date,
    load_theme_daily_board_series,
    load_theme_daily_mainlines,
    parse_hhmmss,
    render_markdown_report,
    summarize_dual_objective,
)
from scripts.stockdb_supervisor import ensure_stockdb_running  # noqa: E402
from scripts.stockdb_theme_fund import _load_local_rd  # noqa: E402
from scripts.tdx_concept_heat import (  # noqa: E402
    DEFAULT_EXCLUDE,
    invert_blocks,
    read_gn_blocks,
)
from scripts.tdx_lianban import (  # noqa: E402
    DEFAULT_TDX,
    FIELDS,
    daily_ladder_from_data,
    latdate,
    list_trade_dates,
    read_float_shares,
    read_names,
    scan_daily,
    write_csv,
)
from scripts.yijiner_tdx_baseline import load_em_ladders  # noqa: E402


def _ymd_int(dt: datetime) -> int:
    return int(dt.strftime("%Y%m%d"))


def collect_ladders_and_bars(
    tdx: str,
    *,
    start: int,
    end: int,
    lookback: int,
) -> tuple[list[dict], list[str], int, dict]:
    print(f"[scan] vipdoc lookback={lookback} …")
    data, latest = scan_daily(tdx, lookback=lookback)
    names = read_names(tdx)
    shares = read_float_shares(tdx)
    dates_i = list_trade_dates(data, start=start, end=min(end, latest))
    if len(dates_i) < 2:
        raise SystemExit(f"FAIL: 交易日不足（got {len(dates_i)}, latest={latest}）")
    print(f"[scan] {len(dates_i)} 日 {dates_i[0]} → {dates_i[-1]}")
    merged: list[dict] = []
    dates: list[str] = []
    for i, day in enumerate(dates_i, 1):
        rows, _g, asof, _p = daily_ladder_from_data(data, names, shares, day)
        rows = sorted(rows, key=lambda r: (-int(r["lbts"]), r["code"]))
        merged.extend(rows)
        dates.append(latdate(asof))
        if i == 1 or i == len(dates_i) or i % 10 == 0:
            print(f"  [{i}/{len(dates_i)}] {latdate(asof)} zt={len(rows)}")
    return merged, dates, latest, data


def fetch_fund_map(
    events: list[dict],
    *,
    stockdb_home: str,
    host: str,
    port: int,
    chunk_size: int = 100,
) -> dict[tuple[str, str], dict]:
    by_date: dict[str, set[str]] = defaultdict(set)
    for ev in events:
        by_date[str(ev.get("date") or "")[:10]].add(str(ev.get("code") or ""))
    rd = _load_local_rd(Path(stockdb_home), host, port)
    out: dict[tuple[str, str], dict] = {}
    dates = sorted(by_date)
    for i, ymd in enumerate(dates, 1):
        codes = sorted(c for c in by_date[ymd] if c)
        if not codes:
            continue
        d8 = ymd.replace("-", "")
        try:
            raw, meta = fetch_stockdb_moneyflow(rd, codes, d8, chunk_size=chunk_size)
            rows = normalize_stockdb_rows(raw, d8)
        except StockDBFundFlowError as exc:
            print(f"[fund] FAIL {ymd}: {exc}")
            continue
        for row in rows:
            out[(ymd, row["code"])] = row
        print(
            f"[fund] [{i}/{len(dates)}] {ymd}  "
            f"req={meta.get('requested_stocks')} got={len(rows)}"
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="一进二双目标：晋级 × StockDB 可交易期望")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--out", default=str(_REPO / "outputs" / "yijiner_dual"))
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--from-date", default="")
    ap.add_argument("--to-date", default="")
    ap.add_argument("--lookback", type=int, default=160)
    ap.add_argument(
        "--stockdb-home", default=os.getenv("STOCKDB_HOME") or r"D:\数据库\stockdb"
    )
    ap.add_argument("--host", default=os.getenv("STOCKDB_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("STOCKDB_PORT", "7899")))
    ap.add_argument("--skip-fund", action="store_true")
    ap.add_argument("--no-em", action="store_true")
    ap.add_argument(
        "--opt-early-mv",
        action="store_true",
        help="使用本地最优规则：早封<=10:30 + 市值10-100 + 开板<=1，不要求伪主线",
    )
    ap.add_argument(
        "--require-mined-mainline",
        action="store_true",
        help="方案筛选要求命中 theme_daily 挖掘主线（TopK 行业/概念）",
    )
    ap.add_argument(
        "--theme-daily-dir",
        default=str(_REPO / "outputs" / "theme_daily"),
        help="theme_daily 日契约根目录",
    )
    ap.add_argument("--mainline-top-k", type=int, default=3)
    ap.add_argument("--mainline-min-zt", type=int, default=3)
    ap.add_argument(
        "--mainline-require-height",
        action="store_true",
        help="挖掘主线额外要求 max_lbts>=2",
    )
    ap.add_argument(
        "--max-theme-seal-rank",
        type=int,
        default=0,
        help="题材内首封位次上限（1=仅最早，2=前两只）；0=不强制",
    )
    ap.add_argument(
        "--require-theme-early",
        action="store_true",
        help="方案筛选要求题材最早板（默认 rank<=2，可用 --max-theme-seal-rank 改）",
    )
    ap.add_argument(
        "--shenghua",
        action="store_true",
        help="升华版预设：早封市值 + 气候门控 + 题材最早板≤2",
    )
    ap.add_argument(
        "--require-theme-climate",
        action="store_true",
        help="仅升温连续/延续确认日做；退潮/一日游空仓（lifecycle×rotation×continuation）",
    )
    ap.add_argument(
        "--no-day-climate",
        action="store_true",
        help="气候门控时不要求 rotation_stage 日交接升温",
    )
    ap.add_argument("--climate-lookback", type=int, default=15)
    ap.add_argument("--boards", default="主板")
    args = ap.parse_args(argv)
    if args.shenghua:
        args.opt_early_mv = True
        args.require_theme_climate = True
        args.require_theme_early = True
        if int(args.max_theme_seal_rank) <= 0:
            args.max_theme_seal_rank = 2
    Path(args.out).mkdir(parents=True, exist_ok=True)

    end = int(args.to_date) if args.to_date else _ymd_int(datetime.now())
    start = (
        int(args.from_date)
        if args.from_date
        else _ymd_int(datetime.now() - timedelta(days=max(2, args.days)))
    )

    merged, dates, latest, bar_data = collect_ladders_and_bars(
        args.tdx,
        start=start,
        end=end,
        lookback=args.lookback,
    )
    write_csv(Path(args.out) / "lianban_ladder_range.csv", merged, FIELDS)

    blocks = read_gn_blocks(args.tdx)
    code_to_concepts = invert_blocks(blocks)
    events = build_promote_events(
        index_ladder_by_date(merged),
        dates,
        code_to_concepts=code_to_concepts,
        exclude_concepts=set(DEFAULT_EXCLUDE),
    )

    em_by_date: dict = {}
    early_cap = (
        int(args.max_theme_seal_rank) if int(args.max_theme_seal_rank) > 0 else 2
    )
    if args.no_em:
        enriched = list(events)
        for r in enriched:
            r.setdefault("em_enriched", False)
            r.setdefault("tradeable", str(r.get("board_type") or "") != "一字板")
        enriched = enrich_events_with_theme_seal_rank(
            enriched,
            None,
            early_max_rank=early_cap,
        )
    else:
        em_dirs = [
            str(_REPO / "outputs" / "lianban" / "em_hybk"),
            str(_REPO / "outputs" / "lianban"),
        ]
        em_by_date = load_em_ladders(em_dirs, dates)
        enriched = enrich_events_with_em(events, em_by_date)
        enriched = enrich_events_with_theme_seal_rank(
            enriched,
            em_by_date,
            early_max_rank=early_cap,
        )
        print(
            f"[em] days={len(em_by_date)} enriched="
            f"{sum(1 for e in enriched if e.get('em_enriched'))}/{len(enriched)}"
        )

    enriched = attach_payoff_from_bars(enriched, bar_data)
    payoff_n = sum(1 for e in enriched if e.get("ret_close_pct") is not None)
    print(f"[payoff] ret_close available {payoff_n}/{len(enriched)}")

    ml_by_date = load_theme_daily_mainlines(
        args.theme_daily_dir,
        dates,
        top_k=args.mainline_top_k,
        min_zt=args.mainline_min_zt,
        require_height=args.mainline_require_height,
    )
    enriched = enrich_events_with_mined_mainline(enriched, ml_by_date)
    ml_days = sum(1 for v in ml_by_date.values() if v.get("available"))
    ml_hit = sum(1 for e in enriched if e.get("in_mined_mainline"))
    early_n = sum(1 for e in enriched if e.get("is_theme_early"))
    follower_n = sum(1 for e in enriched if e.get("is_theme_follower"))
    print(
        f"[mainline] theme_daily days={ml_days}/{len(dates)}  "
        f"hit={ml_hit}/{len(enriched)}  "
        f"top_k={args.mainline_top_k} min_zt={args.mainline_min_zt}"
    )
    print(
        f"[theme-rank] early(rank<={early_cap})={early_n}  "
        f"follower={follower_n}  "
        f"unknown={len(enriched) - early_n - follower_n}"
    )

    board_series = load_theme_daily_board_series(
        args.theme_daily_dir,
        end_ymd=dates[-1],
        max_days=max(40, int(args.climate_lookback) + len(dates) + 5),
    )
    climate_by_date = build_theme_climate_by_date(
        board_series,
        dates,
        lookback=args.climate_lookback,
    )
    enriched = enrich_events_with_theme_climate(enriched, climate_by_date)
    clim_ok = sum(1 for e in enriched if e.get("climate_allow"))
    clim_fade = sum(
        1 for e in enriched if str(e.get("theme_climate_gate") or "") == "退潮/一日游"
    )
    clim_days = sum(1 for d in dates if (climate_by_date.get(d) or {}).get("available"))
    print(
        f"[climate] days={clim_days}/{len(dates)}  "
        f"allow={clim_ok}/{len(enriched)}  fade/daytrip={clim_fade}"
    )

    if args.skip_fund:
        funded = enrich_events_with_fund(enriched, {})
        print("[fund] skipped")
    else:
        status = ensure_stockdb_running(args.stockdb_home, args.host, args.port)
        if not status.get("ok"):
            raise SystemExit(f"StockDB unavailable: {status}")
        fund_map = fetch_fund_map(
            enriched,
            stockdb_home=args.stockdb_home,
            host=args.host,
            port=args.port,
        )
        funded = enrich_events_with_fund(enriched, fund_map)
        print(
            f"[fund] coverage "
            f"{sum(1 for e in funded if e.get('fund_enriched'))}/{len(funded)}"
        )

    board_set = {b.strip() for b in args.boards.split(",") if b.strip()} or None
    require_early = bool(args.require_theme_early or int(args.max_theme_seal_rank) > 0)
    seal_rank_cap = (
        int(args.max_theme_seal_rank) if int(args.max_theme_seal_rank) > 0 else 2
    )
    if args.opt_early_mv:
        scheme_kw = {
            "drop_isolated": False,
            "require_mainline": False,
            "drop_yizi": True,
            "drop_st": True,
            "boards": board_set,
            "mv_min": 10.0,
            "mv_max": 100.0,
            "emotion_allow": {"主升", "震荡"},
            "max_first_zt_sec": 10 * 3600 + 30 * 60,
            "max_break_count": 1,
            "require_em": not args.no_em,
            "prefer_theme_mainline": False,
            "require_mined_mainline": args.require_mined_mainline,
            "require_theme_early": require_early,
            "max_theme_seal_rank": seal_rank_cap if require_early else None,
            "require_theme_climate": args.require_theme_climate,
            "require_day_climate": not args.no_day_climate,
        }
    else:
        scheme_kw = {
            "drop_isolated": False,
            "require_mainline": False,
            "drop_yizi": True,
            "drop_st": True,
            "boards": board_set,
            "mv_min": 10.0,
            "mv_max": 100.0,
            "emotion_allow": {"主升", "震荡"},
            "max_first_zt_sec": parse_hhmmss("14:00"),
            "max_break_count": 1,
            "require_em": False,
            "prefer_theme_mainline": False,
            "require_mined_mainline": args.require_mined_mainline,
            "require_theme_early": require_early,
            "max_theme_seal_rank": seal_rank_cap if require_early else None,
            "require_theme_climate": args.require_theme_climate,
            "require_day_climate": not args.no_day_climate,
        }

    scheme_rows = apply_scheme_a(funded, **scheme_kw)
    summary = summarize_dual_objective(funded, scheme_rows)

    fields = [
        "date",
        "next_date",
        "code",
        "name",
        "market",
        "board",
        "board_type",
        "limit_pct",
        "close",
        "limit_price",
        "buy_price",
        "next_open",
        "next_close",
        "ret_open_pct",
        "ret_close_pct",
        "amount_wan",
        "float_mv_yi",
        "promoted",
        "next_lbts",
        "tradeable",
        "first_zt_time",
        "break_count",
        "theme",
        "theme_zt_n",
        "fde",
        "seal_ratio",
        "open_vs_limit",
        "next_open_vs_buy",
        "em_enriched",
        "fund_enriched",
        "fund_confirm",
        "fund_main_over_amount",
        "fund_net_inflow",
        "fund_main_force",
        "fund_super",
        "fund_big",
        "in_mined_mainline",
        "mined_mainline_via",
        "mined_mainline_labels",
        "mined_mainline_available",
        "theme_seal_rank",
        "theme_seal_n",
        "is_theme_early",
        "is_theme_follower",
        "rotation_tag",
        "theme_lifecycle",
        "continuation_verdict",
        "theme_climate_gate",
        "day_climate_gate",
        "climate_allow",
        "emotion_gate",
        "scheme_a_keep",
        "drop_reason",
    ]
    events_path = Path(args.out) / "yijiner_dual_events.csv"
    write_csv(events_path, scheme_rows, fields)

    window = f"{dates[0]} → {dates[-1]}（{len(dates)} 日，vipdoc latest={latest}）"
    source = "TDX lday 收益 + 东财首封 + StockDB 资金流 + theme_daily 挖掘主线"
    title = "一进二双目标：晋级率 × 可交易期望（StockDB + 挖掘主线）"
    if args.require_mined_mainline:
        title += "【强制主线前提】"
    if require_early:
        title += f"【题材最早≤{seal_rank_cap}】"
    if args.require_theme_climate:
        title += "【气候门控】"
    md = render_markdown_report(
        summary,
        title=title,
        window=window,
        source=source,
    )
    report_path = Path(args.out) / "yijiner_dual_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write(md)
    summary_path = Path(args.out) / "yijiner_dual_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "window": window,
                "source": source,
                "summary": summary,
                "params": scheme_kw
                | {
                    "boards": sorted(board_set) if board_set else None,
                    "opt_early_mv": args.opt_early_mv,
                    "require_mined_mainline": args.require_mined_mainline,
                    "mainline_top_k": args.mainline_top_k,
                    "mainline_min_zt": args.mainline_min_zt,
                    "mainline_require_height": args.mainline_require_height,
                    "theme_daily_dir": args.theme_daily_dir,
                    "require_theme_early": require_early,
                    "max_theme_seal_rank": seal_rank_cap if require_early else None,
                    "require_theme_climate": args.require_theme_climate,
                    "require_day_climate": not args.no_day_climate,
                    "climate_lookback": args.climate_lookback,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    dual = summary.get("dual") or {}
    print("\n== 双目标 ==")
    for name, key in (
        ("全样本", "all"),
        ("可交易", "tradeable"),
        ("方案筛选", "scheme_a"),
        ("资金确认", "fund_confirm"),
        ("方案∩资金", "scheme_a_and_fund"),
        ("挖掘主线", "mined_mainline"),
        ("方案∩主线", "scheme_a_and_mined"),
        ("方案∩主线∩资", "scheme_a_mined_and_fund"),
        ("题材最早板", "theme_early"),
        ("题材补涨", "theme_follower"),
        ("方案∩最早", "scheme_a_and_early"),
        ("主线∩最早", "mined_and_early"),
        ("方案∩主线∩早", "scheme_a_mined_and_early"),
        ("气候确认", "climate_allow"),
        ("退潮一日游", "climate_deny_fade"),
        ("方案∩气候", "scheme_a_and_climate"),
        ("方案∩气候∩早", "scheme_a_climate_and_early"),
        ("T开盘≥99%", "t_open_near_limit"),
        ("T+1开盘非弱", "t1_open_ok"),
        ("T+1开盘弱砸", "t1_open_weak"),
    ):
        block = dual.get(key) or {}
        print(
            f"{name:10} 晋级 {format_rate(block.get('promote') or {})}  |  "
            f"收盘期望 {format_payoff(block.get('payoff_close') or {})}"
        )
    print(f"事件表 {events_path}")
    print(f"报告   {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
