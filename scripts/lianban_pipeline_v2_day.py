#!/usr/bin/env python3
"""连板流水线 V2 日更：四标签 + 一进二精选 Top3 + 二进三身份分档。

用法：
  python scripts/lianban_pipeline_v2_day.py --days 5
  python scripts/lianban_pipeline_v2_day.py --asof 20261126 --days 8
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.daily_elite_labels import format_labels_markdown  # noqa: E402
from quant.analysis.lianban_pipeline_v2 import build_pipeline_v2_payload  # noqa: E402
from scripts.tdx_concept_heat import invert_blocks, read_gn_blocks  # noqa: E402
from scripts.tdx_lianban import (  # noqa: E402
    DEFAULT_TDX,
    daily_ladder_from_data,
    list_trade_dates,
    read_float_shares,
    read_names,
    scan_daily,
)


def _ymd_int(s: str) -> int:
    s = str(s).replace("-", "")[:8]
    return int(s)


def collect_recent_ladders(
    tdx: str,
    *,
    asof: int,
    days: int,
    lookback: int,
) -> tuple[dict[str, list[dict]], list[str]]:
    data, latest = scan_daily(tdx, lookback=lookback)
    names = read_names(tdx)
    shares = read_float_shares(tdx)
    end = min(asof, latest)
    start_dt = datetime.strptime(str(end), "%Y%m%d") - timedelta(days=max(days * 2, 20))
    start = int(start_dt.strftime("%Y%m%d"))
    dates_i = list_trade_dates(data, start=start, end=end)
    dates_i = dates_i[-max(3, days) :]
    ladder: dict[str, list[dict]] = {}
    dates: list[str] = []
    for day in dates_i:
        rows, _g, _asof, _prev = daily_ladder_from_data(data, names, shares, day)
        ymd = f"{str(day)[:4]}-{str(day)[4:6]}-{str(day)[6:8]}"
        ladder[ymd] = sorted(rows, key=lambda r: (-int(r["lbts"]), r["code"]))
        dates.append(ymd)
    return ladder, dates


def _enrich_themes(
    ladder: dict[str, list[dict]],
    code_to_concepts: dict[str, list[str]],
) -> None:
    for rows in ladder.values():
        for r in rows:
            if r.get("theme"):
                continue
            cons = code_to_concepts.get(str(r.get("code") or ""), [])
            if cons:
                r["theme"] = str(cons[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="连板流水线 V2 日更")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--asof", default="", help="YYYYMMDD，默认 TDX 最新")
    ap.add_argument("--days", type=int, default=5, help="回看交易日数")
    ap.add_argument("--lookback", type=int, default=80)
    ap.add_argument(
        "--out",
        default=str(_REPO / "outputs" / "lianban_v2"),
    )
    args = ap.parse_args()

    asof = _ymd_int(args.asof) if args.asof else 99999999
    print(f"[v2] scan tdx lookback={args.lookback} …")
    ladder, dates = collect_recent_ladders(
        args.tdx,
        asof=asof if args.asof else 99999999,
        days=args.days,
        lookback=args.lookback,
    )
    if len(dates) < 3:
        raise SystemExit(f"FAIL: 交易日不足 got={dates}")

    code_to_concepts: dict[str, list[str]] = {}
    try:
        blocks = read_gn_blocks(args.tdx)
        code_to_concepts = invert_blocks(blocks)
        _enrich_themes(ladder, code_to_concepts)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] concepts skip: {exc}")

    payload = build_pipeline_v2_payload(ladder, dates, asof=dates[-1], top_n=3)
    if not payload.get("ok"):
        raise SystemExit(f"FAIL: {payload.get('error')}")

    labels = payload["labels"]
    asof_ymd = payload["trade_date"]
    top1 = list((payload.get("yijiner") or {}).get("top") or [])
    watch1 = list((payload.get("yijiner") or {}).get("watch") or [])
    top2 = list((payload.get("erjinsan") or {}).get("top") or [])
    watch2 = list((payload.get("erjinsan") or {}).get("watch") or [])
    print(
        f"[v2] {asof_ymd} stage={labels['emotion_stage']} "
        f"mode={labels['trade_mode']} effect={labels['effect']} "
        f"cap={labels['position_cap_cheng']}"
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    d8 = asof_ymd.replace("-", "")
    md_path = output_dir / f"CAND_V2_{d8}.md"
    json_path = output_dir / f"CAND_V2_{d8}.json"

    lines = [
        f"# 连板流水线 V2 候选 · {asof_ymd}",
        "",
        format_labels_markdown(labels).rstrip(),
        "",
        "## 一进二 · 可打 Top≤3",
        "",
        "| # | code | name | score | 仓位成 | 主线 |",
        "|---|------|------|-------|--------|------|",
    ]
    if not top1:
        lines.append("| — | — | — | — | — | 空仓或无过门 |")
    lines.extend(
        f"| {r.get('pick_rank')} | {r.get('code')} | {r.get('name')} | "
        f"{r.get('score')} | {r.get('suggest_cheng')} | "
        f"{'Y' if r.get('is_mainline') else ''} |"
        for r in top1
    )
    lines.extend(
        [
            "",
            "## 一进二 · 观察",
            "",
            "| code | name | score |",
            "|------|------|-------|",
        ]
    )
    lines.extend(
        f"| {r.get('code')} | {r.get('name')} | {r.get('score')} |"
        for r in watch1[:15]
    )
    if not watch1:
        lines.append("| — | — | — |")

    lines.extend(
        [
            "",
            "## 二进三 · 可打 Top≤3（身份分档）",
            "",
            "| # | code | name | priority | 最高标 | 题材最早 | 跟风 | 仓位成 |",
            "|---|------|------|----------|--------|----------|------|--------|",
        ]
    )
    if not top2:
        lines.append("| — | — | — | — | — | — | — | 空仓或无过门 |")
    lines.extend(
        f"| {r.get('pick_rank')} | {r.get('code')} | {r.get('name')} | "
        f"{r.get('priority')} | "
        f"{'Y' if r.get('is_max_height') else ''} | "
        f"{'Y' if r.get('is_theme_earliest_lb2') else ''} | "
        f"{'Y' if r.get('is_follower') else ''} | "
        f"{r.get('suggest_cheng')} |"
        for r in top2
    )
    lines.extend(
        [
            "",
            "## 二进三 · 观察",
            "",
            "| code | name | priority | 跟风 |",
            "|------|------|----------|------|",
        ]
    )
    lines.extend(
        f"| {r.get('code')} | {r.get('name')} | {r.get('priority')} | "
        f"{'Y' if r.get('is_follower') else ''} |"
        for r in watch2[:15]
    )
    if not watch2:
        lines.append("| — | — | — | — |")

    lines.extend(
        [
            "",
            "## 执行提醒",
            "",
            "- 弱开/砸开 → 开盘卖",
            "- 未晋级 → 不隔夜赌下一板",
            "- 澄清/梯队崩/MA5 死 → 逻辑退出",
            "",
        ]
    )

    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    print(f"[ok] {md_path}")
    print(f"[ok] {json_path}")
    print(f"[ok] 一进二可打={len(top1)} 二进三可打={len(top2)}")


if __name__ == "__main__":
    main()
