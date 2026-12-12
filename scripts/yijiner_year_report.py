#!/usr/bin/env python3
"""一进二一年期验证回测：详细 MD + 多表 XLSX。

用法：
  python scripts/yijiner_year_report.py --from-date 20241127 --to-date 20261126
  python scripts/yijiner_year_report.py --from-date 20241127 --to-date 20261126 \
      --skip-fund
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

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
    index_ladder_by_date,
    load_theme_daily_board_series,
    load_theme_daily_mainlines,
    next_open_bucket,
    open_vs_limit_bucket,
    payoff_stats,
    rate,
    seal_ratio_bucket,
    summarize_dual_objective,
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
from scripts.yijiner_dual_objective import fetch_fund_map  # noqa: E402
from scripts.yijiner_tdx_baseline import load_em_ladders  # noqa: E402

try:
    from scripts.stockdb_supervisor import ensure_stockdb_running
except Exception:  # pragma: no cover
    ensure_stockdb_running = None  # type: ignore


def _truthy(v) -> bool:
    return str(v).lower() in ("1", "true", "yes")


def _f(v):
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def filter_real_trade_dates(
    data, dates_i: list[int], *, min_stocks: int = 1500
) -> list[int]:
    """剔除「仅少数股票有 bar」的伪交易日（union 日历噪声）。"""
    counts: dict[int, int] = defaultdict(int)
    for bars in data.values():
        for b in bars:
            counts[int(b[0])] += 1
    return [d for d in dates_i if counts.get(d, 0) >= min_stocks]


def dual_block_table(dual: dict) -> list[dict]:
    labels = [
        ("全样本", "all"),
        ("可交易", "tradeable"),
        ("方案筛选", "scheme_a"),
        ("资金确认", "fund_confirm"),
        ("方案∩资金", "scheme_a_and_fund"),
        ("挖掘主线", "mined_mainline"),
        ("方案∩主线", "scheme_a_and_mined"),
        ("题材最早板", "theme_early"),
        ("题材补涨", "theme_follower"),
        ("方案∩最早", "scheme_a_and_early"),
        ("气候确认", "climate_allow"),
        ("退潮/一日游", "climate_deny_fade"),
        ("方案∩气候", "scheme_a_and_climate"),
        ("方案∩气候∩最早", "scheme_a_climate_and_early"),
        ("T日开盘≥99%", "t_open_near_limit"),
        ("T+1开盘非弱", "t1_open_ok"),
        ("T+1开盘弱/砸", "t1_open_weak"),
    ]
    rows = []
    for name, key in labels:
        block = dual.get(key) or {}
        pr = block.get("promote") or {}
        pc = block.get("payoff_close") or {}
        po = block.get("payoff_open") or {}
        rows.append(
            {
                "集合": name,
                "key": key,
                "晋级_n": pr.get("n"),
                "晋级_hits": pr.get("hits"),
                "晋级率": pr.get("rate"),
                "收盘_n": pc.get("n"),
                "收盘期望_pct": pc.get("mean_pct"),
                "收盘中位_pct": pc.get("median_pct"),
                "收盘胜率": pc.get("win_rate"),
                "开盘_n": po.get("n"),
                "开盘期望_pct": po.get("mean_pct"),
                "开盘胜率": po.get("win_rate"),
            }
        )
    return rows


def layer_rows(summary: dict) -> list[dict]:
    out = []
    for field, rows in (summary.get("layers") or {}).items():
        out.extend(
            {
                "因子": field,
                "分档": r.get("bucket"),
                "n": r.get("n"),
                "hits": r.get("hits"),
                "晋级率": r.get("rate"),
            }
            for r in rows
        )
    return out


def daily_stats(events: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for e in events:
        by[str(e.get("date") or "")[:10]].append(e)
    rows = []
    for d in sorted(by):
        xs = by[d]
        kept = [e for e in xs if _truthy(e.get("scheme_a_keep"))]
        pr = rate(xs)
        pk = rate(kept)
        pay = payoff_stats(xs, only_tradeable=True)
        payk = payoff_stats(kept, only_tradeable=True)
        rows.append(
            {
                "date": d,
                "首板n": pr.get("n"),
                "晋级hits": pr.get("hits"),
                "晋级率": pr.get("rate"),
                "收盘期望": pay.get("mean_pct"),
                "方案保留n": pk.get("n"),
                "方案晋级率": pk.get("rate"),
                "方案收盘期望": payk.get("mean_pct"),
                "em覆盖": sum(1 for e in xs if _truthy(e.get("em_enriched"))),
                "最早板n": sum(1 for e in xs if _truthy(e.get("is_theme_early"))),
                "气候确认n": sum(1 for e in xs if _truthy(e.get("climate_allow"))),
            }
        )
    return rows


def coverage_rows(events: list[dict], dates: list[str]) -> list[dict]:
    n = len(events) or 1
    return [
        {"指标": "交易日数", "数值": len(dates)},
        {"指标": "首板事件数", "数值": len(events)},
        {
            "指标": "东财首封覆盖",
            "数值": round(
                sum(1 for e in events if _truthy(e.get("em_enriched"))) / n, 4
            ),
        },
        {
            "指标": "题材位次可知",
            "数值": round(
                sum(1 for e in events if e.get("theme_seal_rank") not in ("", None))
                / n,
                4,
            ),
        },
        {
            "指标": "气候日可用命中",
            "数值": round(
                sum(1 for e in events if _truthy(e.get("climate_available"))) / n, 4
            ),
        },
        {
            "指标": "气候确认占比",
            "数值": round(
                sum(1 for e in events if _truthy(e.get("climate_allow"))) / n, 4
            ),
        },
        {
            "指标": "挖掘主线命中",
            "数值": round(
                sum(1 for e in events if _truthy(e.get("in_mined_mainline"))) / n, 4
            ),
        },
        {
            "指标": "资金覆盖",
            "数值": round(
                sum(1 for e in events if _truthy(e.get("fund_enriched"))) / n, 4
            ),
        },
        {
            "指标": "有seal_ratio",
            "数值": round(
                sum(1 for e in events if _f(e.get("seal_ratio")) is not None) / n, 4
            ),
        },
        {
            "指标": "有open_vs_limit",
            "数值": round(
                sum(1 for e in events if _f(e.get("open_vs_limit")) is not None) / n, 4
            ),
        },
    ]


def write_xlsx(path: str, sheets: dict[str, list[dict]]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(title=name[:31])
        if not rows:
            ws.append(["(空)"])
            continue
        headers = list(rows[0].keys())
        ws.append(headers)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append([r.get(h) for h in headers])
        for i, h in enumerate(headers, 1):
            width = min(28, max(10, len(str(h)) + 2))
            ws.column_dimensions[get_column_letter(i)].width = width
    wb.save(path)


def write_md(
    path: str,
    *,
    window: str,
    coverage: list[dict],
    dual_rows: list[dict],
    note: str,
) -> None:
    lines = [
        "# 一进二一年期验证回测报告",
        "",
        f"- 窗口：{window}",
        f"- 生成：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "- 口径：T 日 lbts=1 → T+1 lbts≥2 计晋级；涨停价买入 → 次日开/收盘期望",
        "- 主方案（升华预设）：主板 + 早封≤10:30 + 开板≤1 + "
        "市值10–100 + 气候确认 + 最早板≤2",
        "",
        "## 数据覆盖",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
    ]
    lines.extend(f"| {r['指标']} | {r['数值']} |" for r in coverage)
    lines += [
        "",
        note,
        "",
        "## 双目标总表",
        "",
        "| 集合 | n | 晋级率 | 收盘期望 | 收盘胜率 | 开盘期望 |",
        "|------|---|--------|----------|----------|----------|",
    ]
    for r in dual_rows:
        n = r.get("晋级_n") or 0
        pr = r.get("晋级率")
        pc = r.get("收盘期望_pct")
        pw = r.get("收盘胜率")
        po = r.get("开盘期望_pct")
        pr_s = f"{pr * 100:.1f}%" if pr is not None else "—"
        pc_s = f"{pc:+.2f}%" if pc is not None else "—"
        pw_s = f"{pw * 100:.0f}%" if pw is not None else "—"
        po_s = f"{po:+.2f}%" if po is not None else "—"
        lines.append(f"| {r['集合']} | {n} | {pr_s} | {pc_s} | {pw_s} | {po_s} |")
    lines += [
        "",
        "## 结论要点",
        "",
        "1. 一年窗以 **TDX 晋级/收益基线** 为主；"
        "东财首封/气候/位次覆盖不足时，升华交集样本会显著小于基线。",
        "2. 报告与 XLSX 同步：总览 / 分层 / 逐日 / 全事件 / 方案保留事件。",
        "3. n&lt;30 的集合仅作假设，不作为实盘唯一依据。",
        "",
        "配套表格：同目录 `yijiner_year_report.xlsx`",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="一进二一年期验证报告 + XLSX")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--from-date", default="20241127")
    ap.add_argument("--to-date", default="20261126")
    ap.add_argument("--lookback", type=int, default=400)
    ap.add_argument(
        "--min-stocks",
        type=int,
        default=1500,
        help="伪交易日过滤：当日有 bar 的股票下限",
    )
    ap.add_argument("--out", default=str(_REPO / "outputs" / "yijiner_year"))
    ap.add_argument(
        "--theme-daily-dir", default=str(_REPO / "outputs" / "theme_daily")
    )
    ap.add_argument("--skip-fund", action="store_true")
    ap.add_argument(
        "--stockdb-home", default=os.getenv("STOCKDB_HOME") or r"D:\数据库\stockdb"
    )
    ap.add_argument("--host", default=os.getenv("STOCKDB_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("STOCKDB_PORT", "7899")))
    ap.add_argument("--boards", default="主板")
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    start = int(args.from_date)
    end = int(args.to_date)
    print(f"[scan] lookback={args.lookback} {start}→{end} …")
    data, latest = scan_daily(args.tdx, lookback=args.lookback)
    names = read_names(args.tdx)
    shares = read_float_shares(args.tdx)
    dates_i = list_trade_dates(data, start=start, end=min(end, latest))
    print(f"[scan] raw_dates={len(dates_i)} latest={latest}")
    dates_i = filter_real_trade_dates(data, dates_i, min_stocks=args.min_stocks)
    print(f"[scan] filtered_dates={len(dates_i)} ({dates_i[0]}→{dates_i[-1]})")
    if len(dates_i) < 2:
        raise SystemExit("FAIL: 有效交易日不足")

    merged: list[dict] = []
    dates: list[str] = []
    for i, day in enumerate(dates_i, 1):
        rows, _g, asof, _p = daily_ladder_from_data(data, names, shares, day)
        rows = sorted(rows, key=lambda r: (-int(r["lbts"]), r["code"]))
        merged.extend(rows)
        dates.append(latdate(asof))
        if i == 1 or i == len(dates_i) or i % 20 == 0:
            print(f"  [{i}/{len(dates_i)}] {latdate(asof)} zt={len(rows)}")

    write_csv(Path(args.out) / "lianban_ladder_range.csv", merged, FIELDS)
    blocks = read_gn_blocks(args.tdx)
    code_to_concepts = invert_blocks(blocks)
    events = build_promote_events(
        index_ladder_by_date(merged),
        dates,
        code_to_concepts=code_to_concepts,
        exclude_concepts=set(DEFAULT_EXCLUDE),
    )

    em_dirs = [
        str(_REPO / "outputs" / "lianban" / "em_hybk"),
        str(_REPO / "outputs" / "lianban"),
    ]
    em_by_date = load_em_ladders(em_dirs, dates)
    enriched = enrich_events_with_em(events, em_by_date)
    enriched = enrich_events_with_theme_seal_rank(
        enriched, em_by_date, early_max_rank=2
    )
    enriched = attach_payoff_from_bars(enriched, data)
    print(
        f"[em] days={len(em_by_date)} enriched="
        f"{sum(1 for e in enriched if e.get('em_enriched'))}/{len(enriched)}"
    )

    ml = load_theme_daily_mainlines(args.theme_daily_dir, dates, top_k=3, min_zt=3)
    enriched = enrich_events_with_mined_mainline(enriched, ml)
    series = load_theme_daily_board_series(
        args.theme_daily_dir,
        end_ymd=dates[-1],
        max_days=max(40, len(dates) + 10),
    )
    climate = build_theme_climate_by_date(series, dates, lookback=15)
    enriched = enrich_events_with_theme_climate(enriched, climate)

    if args.skip_fund:
        funded = enrich_events_with_fund(enriched, {})
        print("[fund] skipped")
    else:
        if ensure_stockdb_running is None:
            funded = enrich_events_with_fund(enriched, {})
            print("[fund] unavailable, skipped")
        else:
            status = ensure_stockdb_running(args.stockdb_home, args.host, args.port)
            if not status.get("ok"):
                print(f"[fund] StockDB unavailable: {status}; skip")
                funded = enrich_events_with_fund(enriched, {})
            else:
                fmap = fetch_fund_map(
                    enriched,
                    stockdb_home=args.stockdb_home,
                    host=args.host,
                    port=args.port,
                )
                funded = enrich_events_with_fund(enriched, fmap)

    board_set = {b.strip() for b in args.boards.split(",") if b.strip()} or None
    # 升华预设；缺东财字段时会被「缺东财富/缺位次/缺气候」剔除 → 覆盖不足时 n 小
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
        "require_em": True,
        "prefer_theme_mainline": False,
        "require_mined_mainline": False,
        "require_theme_early": True,
        "max_theme_seal_rank": 2,
        "require_theme_climate": True,
        "require_day_climate": True,
    }
    scheme_rows = apply_scheme_a(funded, **scheme_kw)
    summary = summarize_dual_objective(funded, scheme_rows)

    # 对照：仅早封市值（不要求气候/最早）
    early_only = apply_scheme_a(
        funded,
        drop_isolated=False,
        require_mainline=False,
        drop_yizi=True,
        drop_st=True,
        boards=board_set,
        mv_min=10.0,
        mv_max=100.0,
        emotion_allow={"主升", "震荡"},
        max_first_zt_sec=10 * 3600 + 30 * 60,
        max_break_count=1,
        require_em=True,
        prefer_theme_mainline=False,
        require_theme_early=False,
        max_theme_seal_rank=None,
        require_theme_climate=False,
    )
    early_kept = [r for r in early_only if r.get("scheme_a_keep")]
    shenghua_kept = [r for r in scheme_rows if r.get("scheme_a_keep")]

    compare = [
        {
            "方案": "全样本",
            **rate(funded),
            "收盘期望": (payoff_stats(funded, only_tradeable=True) or {}).get(
                "mean_pct"
            ),
            "收盘胜率": (payoff_stats(funded, only_tradeable=True) or {}).get(
                "win_rate"
            ),
        },
        {
            "方案": "早封+市值（需东财）",
            **rate(early_kept),
            "收盘期望": (payoff_stats(early_kept, only_tradeable=True) or {}).get(
                "mean_pct"
            ),
            "收盘胜率": (payoff_stats(early_kept, only_tradeable=True) or {}).get(
                "win_rate"
            ),
        },
        {
            "方案": "升华（早封+气候+最早板）",
            **rate(shenghua_kept),
            "收盘期望": (payoff_stats(shenghua_kept, only_tradeable=True) or {}).get(
                "mean_pct"
            ),
            "收盘胜率": (payoff_stats(shenghua_kept, only_tradeable=True) or {}).get(
                "win_rate"
            ),
        },
    ]

    # 导出字段
    event_fields = [
        "date",
        "next_date",
        "code",
        "name",
        "market",
        "board",
        "board_type",
        "limit_price",
        "buy_price",
        "day_open",
        "next_open",
        "next_close",
        "open_vs_limit",
        "ret_open_pct",
        "ret_close_pct",
        "next_open_vs_buy",
        "amount_wan",
        "float_mv_yi",
        "promoted",
        "next_lbts",
        "tradeable",
        "first_zt_time",
        "break_count",
        "fde",
        "seal_ratio",
        "theme",
        "theme_zt_n",
        "em_enriched",
        "in_mined_mainline",
        "theme_seal_rank",
        "is_theme_early",
        "rotation_tag",
        "theme_lifecycle",
        "continuation_verdict",
        "climate_allow",
        "theme_climate_gate",
        "day_climate_gate",
        "fund_confirm",
        "emotion_gate",
        "scheme_a_keep",
        "drop_reason",
    ]
    # 补 seal_ratio 若 enrich 已算
    for r in scheme_rows:
        if r.get("seal_ratio") is None:
            fde, amt = _f(r.get("fde")), _f(r.get("amount_wan"))
            if fde is not None and amt and amt > 0:
                r["seal_ratio"] = round(fde / amt, 4)

    events_csv = Path(args.out) / "yijiner_year_events.csv"
    write_csv(events_csv, scheme_rows, event_fields)
    kept_csv = Path(args.out) / "yijiner_year_shenghua_kept.csv"
    write_csv(kept_csv, shenghua_kept, event_fields)

    dual = summary.get("dual") or {}
    dual_rows = dual_block_table(dual)
    layers = layer_rows(summary)
    daily = daily_stats(scheme_rows)
    cov = coverage_rows(scheme_rows, dates)

    # 额外分层表：seal / open
    extra_layers = []
    for label, fn in (
        ("seal_ratio", seal_ratio_bucket),
        ("open_vs_limit", open_vs_limit_bucket),
        ("next_open", next_open_bucket),
    ):
        buckets = sorted({fn(e) for e in scheme_rows})
        for b in buckets:
            sub = [e for e in scheme_rows if fn(e) == b]
            pr = rate(sub)
            pay = payoff_stats(sub, only_tradeable=True)
            extra_layers.append(
                {
                    "因子": label,
                    "分档": b,
                    "n": pr.get("n"),
                    "晋级率": pr.get("rate"),
                    "收盘期望": pay.get("mean_pct"),
                    "收盘胜率": pay.get("win_rate"),
                }
            )

    xlsx_path = Path(args.out) / "yijiner_year_report.xlsx"
    write_xlsx(
        xlsx_path,
        {
            "00_覆盖率": cov,
            "01_方案对比": compare,
            "02_双目标总表": dual_rows,
            "03_因子分层": layers,
            "04_开盘封单分层": extra_layers,
            "05_逐日统计": daily,
            "06_升华保留事件": [
                {k: r.get(k) for k in event_fields} for r in shenghua_kept
            ],
            "07_全事件": [{k: r.get(k) for k in event_fields} for r in scheme_rows],
            "08_剔除原因": [
                {"原因": k, "数量": v}
                for k, v in sorted(
                    (summary.get("drop_reasons") or {}).items(), key=lambda kv: -kv[1]
                )
            ],
        },
    )

    window = f"{dates[0]} → {dates[-1]}（{len(dates)} 交易日，vipdoc latest={latest}）"
    em_n = sum(1 for e in scheme_rows if _truthy(e.get("em_enriched")))
    note = (
        f"\n> **覆盖说明**：东财 enriched {em_n}/{len(scheme_rows)}；"
        f"升华保留 {len(shenghua_kept)}。"
        f"本地 theme_daily/EM 历史若短于一年，气候与最早板主要落在近月，"
        f"一年窗升华 n 会远小于早封方案——属数据覆盖问题，非策略本身失效。\n"
    )
    md_path = Path(args.out) / "YIJINER_YEAR_REPORT.md"
    write_md(md_path, window=window, coverage=cov, dual_rows=dual_rows, note=note)

    summary_path = Path(args.out) / "yijiner_year_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "window": window,
                "params": scheme_kw
                | {"boards": sorted(board_set) if board_set else None},
                "compare": compare,
                "coverage": cov,
                "summary": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    print("\n== 一年期方案对比 ==")
    for r in compare:
        rr = r.get("rate")
        exp = r.get("收盘期望")
        pr_s = f"{rr * 100:.1f}%" if rr is not None else "—"
        exp_s = f"{exp:+.2f}%" if exp is not None else "—"
        print(f"{r['方案']:22} n={r.get('n'):5}  晋级={pr_s:>7}  期望={exp_s}")
    print(f"报告  {md_path}")
    print(f"Excel {xlsx_path}")
    print(f"事件  {events_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
