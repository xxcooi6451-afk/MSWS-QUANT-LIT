#!/usr/bin/env python3
"""TDX 日线涨停池：一进二日频基线 + 方案A（排除/主线/情绪）分层回测。

用法：
  python scripts/yijiner_tdx_baseline.py --days 60
  python scripts/yijiner_tdx_baseline.py --from-date 20261001 --to-date 20261125
  python scripts/yijiner_tdx_baseline.py --days 40 --boards 主板 --out outputs/yijiner
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.yijiner_promote import (  # noqa: E402
    apply_scheme_a,
    build_promote_events,
    enrich_events_with_em,
    format_rate,
    index_ladder_by_date,
    parse_hhmmss,
    render_markdown_report,
    summarize_baseline,
)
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


def _ymd_int(dt: datetime) -> int:
    return int(dt.strftime("%Y%m%d"))


def load_em_ladders(dirs: list[str], dates: list[str]) -> dict[str, list[dict]]:
    """从若干目录加载东财 ladder，按 YYYY-MM-DD 索引。"""
    want = {d[:10] for d in dates}
    out: dict[str, list[dict]] = {}
    for folder in dirs:
        if not folder or not Path(folder).is_dir():
            continue
        for path in Path(folder).iterdir():
            name = path.name
            if not (name.startswith("lianban_ladder_") and name.endswith(".csv")):
                continue
            if "range" in name or "latest" in name or "daily_" in name:
                continue
            d8 = name[len("lianban_ladder_") : -4]
            if len(d8) != 8 or not d8.isdigit():
                continue
            ymd = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
            if ymd not in want:
                continue
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            # 后加载目录覆盖先加载（em_hybk 优先于根目录）
            if rows:
                out[ymd] = rows
    return out


def collect_ladders(
    tdx: str,
    *,
    start: int,
    end: int,
    lookback: int,
) -> tuple[list[dict], list[str], int]:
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
        rows, _groups, asof, _prev = daily_ladder_from_data(data, names, shares, day)
        rows = sorted(rows, key=lambda r: (-int(r["lbts"]), r["code"]))
        merged.extend(rows)
        dates.append(latdate(asof))
        if i == 1 or i == len(dates_i) or i % 10 == 0:
            print(f"  [{i}/{len(dates_i)}] {latdate(asof)}  zt={len(rows)}")
    return merged, dates, latest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TDX 一进二基线与方案A分层回测")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--out", default=str(_REPO / "outputs" / "yijiner"))
    ap.add_argument(
        "--days", type=int, default=60, help="自然日回溯（未给 from/to 时）"
    )
    ap.add_argument("--from-date", default="", help="YYYYMMDD")
    ap.add_argument("--to-date", default="", help="YYYYMMDD")
    ap.add_argument("--lookback", type=int, default=160, help="扫描日线条数缓冲")
    ap.add_argument(
        "--boards",
        default="主板",
        help="方案A保留板块，逗号分隔；空=不限。默认仅主板",
    )
    ap.add_argument("--mv-min", type=float, default=10.0)
    ap.add_argument("--mv-max", type=float, default=200.0)
    ap.add_argument("--keep-yizi", action="store_true", help="方案A保留一字板")
    ap.add_argument("--keep-isolated", action="store_true", help="方案A不剔孤立")
    ap.add_argument("--no-mainline", action="store_true", help="方案A不要求主线")
    ap.add_argument(
        "--emotion-allow",
        default="主升,震荡",
        help="情绪门控允许档，逗号分隔",
    )
    ap.add_argument(
        "--em-dir",
        action="append",
        default=None,
        help=(
            "东财 ladder 目录（可重复）；"
            "默认 outputs/lianban/em_hybk 与 outputs/lianban"
        ),
    )
    ap.add_argument("--no-em", action="store_true", help="不使用东财富字段增强")
    ap.add_argument(
        "--require-em", action="store_true", help="方案A仅保留已东财增强样本"
    )
    ap.add_argument(
        "--max-first-zt",
        default="14:00",
        help="方案A剔除首封>=该时刻的票；空=不按首封过滤",
    )
    ap.add_argument(
        "--max-break-count",
        type=int,
        default=1,
        help="方案A允许的最大开板次数（默认1；-1=不限制）",
    )
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    end = int(args.to_date) if args.to_date else _ymd_int(datetime.now())
    if args.from_date:
        start = int(args.from_date)
    else:
        start = _ymd_int(datetime.now() - timedelta(days=max(2, args.days)))

    merged, dates, latest = collect_ladders(
        args.tdx,
        start=start,
        end=end,
        lookback=args.lookback,
    )
    write_csv(Path(args.out) / "lianban_ladder_range.csv", merged, FIELDS)

    print("[concept] 读取 GN 板块 …")
    blocks = read_gn_blocks(args.tdx)
    code_to_concepts = invert_blocks(blocks)
    print(f"[concept] concepts={len(blocks)}  code_map={len(code_to_concepts)}")

    by_date = index_ladder_by_date(merged)
    events = build_promote_events(
        by_date,
        dates,
        code_to_concepts=code_to_concepts,
        exclude_concepts=set(DEFAULT_EXCLUDE),
    )

    em_dirs = args.em_dir or [
        str(_REPO / "outputs" / "lianban" / "em_hybk"),
        str(_REPO / "outputs" / "lianban"),
    ]
    if args.no_em:
        enriched = list(events)
        for row in enriched:
            row.setdefault("em_enriched", False)
            row.setdefault("tradeable", str(row.get("board_type") or "") != "一字板")
        print("[em] skipped (--no-em)")
    else:
        em_by_date = load_em_ladders(em_dirs, dates)
        enriched = enrich_events_with_em(events, em_by_date)
        print(
            f"[em] dirs={em_dirs}  days_loaded={len(em_by_date)}  "
            f"enriched={sum(1 for e in enriched if e.get('em_enriched'))}/"
            f"{len(enriched)}"
        )

    board_set = {b.strip() for b in args.boards.split(",") if b.strip()} or None
    emotion_allow = {x.strip() for x in args.emotion_allow.split(",") if x.strip()}

    max_first_zt_sec = None
    if str(args.max_first_zt or "").strip():
        max_first_zt_sec = parse_hhmmss(args.max_first_zt)
        if max_first_zt_sec is None:
            raise SystemExit(f"bad --max-first-zt: {args.max_first_zt}")
    max_break = None if args.max_break_count < 0 else args.max_break_count

    scheme_rows = apply_scheme_a(
        enriched,
        drop_isolated=not args.keep_isolated,
        require_mainline=not args.no_mainline,
        drop_yizi=not args.keep_yizi,
        drop_st=True,
        boards=board_set,
        mv_min=args.mv_min,
        mv_max=args.mv_max,
        emotion_allow=emotion_allow,
        max_first_zt_sec=max_first_zt_sec,
        max_break_count=max_break,
        require_em=bool(args.require_em),
        prefer_theme_mainline=True,
    )
    summary = summarize_baseline(enriched, scheme_rows)

    event_fields = [
        "date",
        "next_date",
        "code",
        "name",
        "board",
        "board_type",
        "limit_pct",
        "amount_wan",
        "float_mv_yi",
        "promoted",
        "next_lbts",
        "best_concept",
        "concept_zt_n",
        "is_mainline",
        "is_isolated",
        "theme",
        "theme_zt_n",
        "is_theme_mainline",
        "is_theme_isolated",
        "first_zt_time",
        "last_zt_time",
        "break_count",
        "fde",
        "em_enriched",
        "tradeable",
        "zt_count",
        "max_lbts",
        "promote_proxy",
        "emotion_gate",
        "scheme_a_keep",
        "drop_reason",
        "source",
    ]
    events_path = Path(args.out) / "yijiner_events.csv"
    write_csv(events_path, scheme_rows, event_fields)

    window = (
        f"{dates[0]} → {dates[-1]}（{len(dates)} 个交易日，vipdoc latest={latest}）"
    )
    source = "通达信 vipdoc/lday 涨停池 + GN 概念" + (
        "" if args.no_em else " + 东财涨停池(首封/炸板/题材)"
    )
    md = render_markdown_report(
        summary,
        title="TDX 一进二日频基线与方案 A 分层回测（东财增强）",
        window=window,
        source=source,
    )
    report_path = Path(args.out) / "yijiner_baseline_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write(md)

    summary_path = Path(args.out) / "yijiner_baseline_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "window": window,
                "source": source,
                "summary": summary,
                "params": {
                    "boards": sorted(board_set) if board_set else None,
                    "mv_min": args.mv_min,
                    "mv_max": args.mv_max,
                    "drop_yizi": not args.keep_yizi,
                    "require_mainline": not args.no_mainline,
                    "drop_isolated": not args.keep_isolated,
                    "emotion_allow": sorted(emotion_allow),
                    "em_dirs": em_dirs,
                    "require_em": bool(args.require_em),
                    "max_first_zt": args.max_first_zt,
                    "max_break_count": args.max_break_count,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n== 结果 ==")
    print("基线  ", format_rate(summary["baseline"]))
    if summary.get("baseline_tradeable"):
        print("可交易", format_rate(summary["baseline_tradeable"]))
    print("方案A ", format_rate(summary["scheme_a"]))
    if summary.get("scheme_a_lift_pp") is not None:
        print(f"提升  {summary['scheme_a_lift_pp']:+.2f} pp")
    if summary.get("em_coverage") is not None:
        print(
            f"东财覆盖 {summary.get('em_enriched_n', 0)}/{summary.get('n_events', 0)}"
            f" ({summary['em_coverage'] * 100:.1f}%)"
        )
    print(f"事件表 {events_path}  rows={len(scheme_rows)}")
    print(f"报告   {report_path}")
    print(f"摘要   {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
