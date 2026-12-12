#!/usr/bin/env python3
"""二进三身份门 vs S_small 回测报告（V2 Phase B3）。

时序：前 70% 训练观察 / 后 30% 盲测；两行同表禁止只报漂亮组。

用法：
  python scripts/erjinsan_identity_backtest.py --from-date 20250101 --to-date 20261126
  python scripts/erjinsan_identity_backtest.py --days 120
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.daily_elite_labels import build_daily_elite_labels  # noqa: E402
from quant.analysis.erjinsan_identity import (  # noqa: E402
    apply_s_small_and_tiers,
    attach_exit_flags,
    build_true_lb2_events,
    evaluate_ma5_dragon_dead,
    render_identity_backtest_md,
    summarize_identity_backtest,
)
from quant.analysis.yijiner_promote import attach_payoff_from_bars  # noqa: E402
from scripts.tdx_concept_heat import invert_blocks, read_gn_blocks  # noqa: E402
from scripts.tdx_lianban import (  # noqa: E402
    DEFAULT_TDX,
    daily_ladder_from_data,
    list_trade_dates,
    read_float_shares,
    read_names,
    scan_daily,
)


def collect_ladders(
    tdx: str,
    *,
    start: int,
    end: int,
    lookback: int,
) -> tuple[dict[str, list[dict]], list[str], dict]:
    print(f"[scan] lookback={lookback} …", flush=True)
    data, latest = scan_daily(tdx, lookback=lookback)
    names = read_names(tdx)
    shares = read_float_shares(tdx)
    dates_i = list_trade_dates(data, start=start, end=min(end, latest))
    if len(dates_i) < 5:
        raise SystemExit(f"FAIL: 交易日不足 {len(dates_i)}")
    print(f"[scan] {len(dates_i)} 日 {dates_i[0]} → {dates_i[-1]}", flush=True)
    ladder: dict[str, list[dict]] = {}
    dates: list[str] = []
    for i, day in enumerate(dates_i, 1):
        rows, _g, _a, _p = daily_ladder_from_data(data, names, shares, day)
        ymd = f"{str(day)[:4]}-{str(day)[4:6]}-{str(day)[6:8]}"
        ladder[ymd] = rows
        dates.append(ymd)
        if i % 40 == 0:
            print(f"  … {i}/{len(dates_i)}", flush=True)
    return ladder, dates, data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--from-date", default="")
    ap.add_argument("--to-date", default="")
    ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--lookback", type=int, default=320)
    ap.add_argument(
        "--out",
        default=str(
            _REPO
            / "outputs"
            / "yijiner_year"
            / "ext_2025"
            / "ERJINSAN_IDENTITY_BACKTEST.md"
        ),
    )
    args = ap.parse_args()

    if args.days:
        end_dt = datetime.now()
        if args.to_date:
            end_dt = datetime.strptime(str(args.to_date)[:8], "%Y%m%d")
        start_dt = end_dt - timedelta(days=int(args.days) * 2)
        start, end = int(start_dt.strftime("%Y%m%d")), int(end_dt.strftime("%Y%m%d"))
    else:
        start = int(str(args.from_date or "20250101")[:8])
        end = int(str(args.to_date or datetime.now().strftime("%Y%m%d"))[:8])

    ladder, dates, bar_data = collect_ladders(
        args.tdx,
        start=start,
        end=end,
        lookback=args.lookback,
    )

    code_to_concepts: dict[str, list[str]] = {}
    try:
        blocks = read_gn_blocks(args.tdx)
        code_to_concepts = invert_blocks(blocks)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] concepts: {exc}", flush=True)

    print("[build] true lb2 events …", flush=True)
    events = build_true_lb2_events(
        ladder,
        dates,
        code_to_concepts=code_to_concepts,
        require_next=True,
    )
    print(f"[build] events={len(events)}", flush=True)

    # 日标签
    labels_by_date: dict[str, dict] = {}
    for ymd in dates:
        labels_by_date[ymd] = build_daily_elite_labels(
            ladder.get(ymd) or [],
            date=ymd,
        )

    tiered = apply_s_small_and_tiers(events, labels_by_date=labels_by_date)
    # 打板收益 + 弱开（T+1 open vs 涨停价）
    for e in tiered:
        if not e.get("limit_price") and e.get("close"):
            e["limit_price"] = e.get("close")
    tiered = attach_payoff_from_bars(tiered, bar_data)
    payoff_n = sum(1 for e in tiered if e.get("ret_open_pct") is not None)
    print(f"[payoff] ret_open {payoff_n}/{len(tiered)}", flush=True)

    # MA5 死亡标记（有日线时）
    ma5_n = 0
    for e in tiered:
        code = str(e.get("code") or "")
        market = str(e.get("market") or "")
        bars = bar_data.get((market, code)) if market else None
        if bars is None and code:
            for (_m, c), b in bar_data.items():
                if c == code:
                    bars = b
                    break
        if not bars:
            continue
        d0 = str(e.get("date") or "").replace("-", "")[:8]
        if not d0.isdigit():
            continue
        closes = [float(bar[4]) for bar in bars if int(bar[0]) <= int(d0)]
        nxt_lb = e.get("next_lbts")
        dead = evaluate_ma5_dragon_dead(
            closes[-20:],
            next_lbts=int(nxt_lb) if nxt_lb is not None else None,
            next_limit_up=bool(e.get("promoted"))
            if e.get("promoted") is not None
            else None,
        )
        e["ma5"] = dead.get("ma5")
        e["below_ma5"] = dead.get("below_ma5")
        e["ma5_dead"] = dead.get("ma5_dead")
        if dead.get("ma5_dead"):
            ma5_n += 1
    print(f"[ma5] dead_flag={ma5_n}", flush=True)

    tiered = attach_exit_flags(tiered, weak_open_lt_pct=0.0)

    # 时序切分
    uniq_dates = sorted({str(e.get("date") or "")[:10] for e in tiered})
    cut = max(1, int(len(uniq_dates) * 0.7))
    train_dates = set(uniq_dates[:cut])
    test_dates = set(uniq_dates[cut:])
    train = [e for e in tiered if str(e.get("date") or "")[:10] in train_dates]
    test = [e for e in tiered if str(e.get("date") or "")[:10] in test_dates]

    sum_all = summarize_identity_backtest(tiered)
    sum_train = summarize_identity_backtest(train)
    sum_test = summarize_identity_backtest(test)

    lines = [
        "# 二进三身份门 vs S_small",
        "",
        f"- 窗口：`{dates[0]}` → `{dates[-1]}`（{len(dates)} 日）",
        f"- 真二板事件：{len(tiered)}",
        f"- 时序切分：训练日 {len(train_dates)} / 盲测日 {len(test_dates)}",
        "",
        "## 全窗",
        "",
        render_identity_backtest_md(sum_all),
        "## 训练段（前 70% 日）",
        "",
        render_identity_backtest_md(sum_train),
        "## 盲测段（后 30% 日）",
        "",
        render_identity_backtest_md(sum_test),
        "## 验收备忘",
        "",
        "- P0 晋级应 ≥ S_small − 2pp **或** 弱开占比更好",
        "- n&lt;30 标假设，仓位降档",
        "- 推荐来源未进硬门（本报告身份=最高标∨题材最早二板）",
        "",
    ]
    text = "\n".join(lines)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(text)
    print(f"[ok] {args.out}")
    for label, block in (
        ("ALL S_small", sum_all["s_small"]),
        ("ALL P0", sum_all["p0"]),
        ("TEST S_small", sum_test["s_small"]),
        ("TEST P0", sum_test["p0"]),
    ):
        r = block.get("rate")
        r_s = f"{r:.1%}" if isinstance(r, float) else "-"
        print(f"  {label}: n={block.get('n')} rate={r_s}")


if __name__ == "__main__":
    main()
