#!/usr/bin/env python3
"""Compare local CYQ engine vs East-Money chip series (akshare stock_cyq_em).

通达信本地无筹码二进制文件；界面 WINNER/COST 与东财 CYQ 同属换手衰减+三角分布
口径。本脚本用 TDX vipdoc K 线 + base.dbf 流通股本推算我方结果，并对拍东财公开序列。

示例：
  python scripts/tdx_chip_compare_em.py --code sz000001 \\
      --start 2025-06-01 --end 2026-11-17 --out outputs/chips
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.chips.engine import (  # noqa: E402
    CyqConfig,
    compute_cyq_series,
    ensure_turnover,
)
from quant.chips.metrics import derive_metrics  # noqa: E402
from quant.data.providers.tdx_local import (  # noqa: E402
    read_day_bars,
    resolve_vipdoc_root,
)


def _float_shares_shares(tdx: str, code: str) -> float:
    """base.dbf LTAG is 万股 → convert to 股."""
    from scripts.tdx_lianban import read_float_shares

    bare = "".join(ch for ch in code if ch.isdigit())
    wan = read_float_shares(tdx).get(bare)
    if wan is None or wan <= 0:
        raise SystemExit(f"流通股本缺失: {bare}")
    return float(wan) * 10_000.0


def _fetch_em(symbol6: str):
    import akshare as ak

    df = ak.stock_cyq_em(symbol=symbol6)
    rows = {}
    for _, r in df.iterrows():
        d = str(r["日期"])[:10]
        rows[d] = {
            "profit_ratio": float(r["获利比例"]),
            "avg_cost": float(r["平均成本"]),
            "cost90_low": float(r["90成本-低"]),
            "cost90_high": float(r["90成本-高"]),
            "concentration90": float(r["90集中度"]),
            "cost70_low": float(r["70成本-低"]),
            "cost70_high": float(r["70成本-高"]),
            "concentration70": float(r["70集中度"]),
        }
    return rows


def _mae(vals: list[float]) -> float | None:
    return None if not vals else sum(abs(v) for v in vals) / len(vals)


def _bias_pct(ours: float, ref: float) -> float | None:
    if ref is None or ref == 0:
        return None
    return (ours - ref) / abs(ref) * 100.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="sz000001")
    ap.add_argument("--start", default="2025-06-01")
    ap.add_argument("--end", default="2026-11-17")
    ap.add_argument("--tdx", default=r"D:\tdx")
    ap.add_argument("--vipdoc", default=None)
    ap.add_argument("--lookback", type=int, default=120)
    ap.add_argument("--out", default="outputs/chips")
    args = ap.parse_args()

    vipdoc = resolve_vipdoc_root(args.vipdoc or Path(args.tdx) / "vipdoc")
    bare = "".join(ch for ch in args.code if ch.isdigit())
    float_shares = _float_shares_shares(args.tdx, args.code)
    bars = read_day_bars(args.code, args.start, args.end, vipdoc=vipdoc)
    if len(bars) < 40:
        print(f"FAIL bars={len(bars)}", file=sys.stderr)
        return 2
    bars = ensure_turnover(bars, float_shares=float_shares)

    # Need lookback warm-up: extend start if possible
    warm_start = "2020-01-01"
    full = read_day_bars(args.code, warm_start, args.end, vipdoc=vipdoc)
    full = ensure_turnover(full, float_shares=float_shares)
    cfg = CyqConfig(lookback=args.lookback)
    series = compute_cyq_series(full, config=cfg, min_bars=min(20, args.lookback // 2))
    ours = {}
    for snap in series:
        if args.start <= snap.date <= args.end:
            m = derive_metrics(snap)
            ours[snap.date] = m

    em = _fetch_em(bare)
    common = sorted(set(ours) & set(em))
    if not common:
        print("FAIL: no overlapping dates", file=sys.stderr)
        return 3

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    diff_path = out_dir / f"chip_diff_em_{bare}.csv"
    fields = [
        "date",
        "ours_profit",
        "em_profit",
        "d_profit",
        "bias_profit_pp",
        "ours_avg",
        "em_avg",
        "d_avg",
        "bias_avg_pct",
        "ours_c90lo",
        "em_c90lo",
        "d_c90lo",
        "ours_c90hi",
        "em_c90hi",
        "d_c90hi",
        "ours_conc90",
        "em_conc90",
        "d_conc90",
        "ours_c70lo",
        "em_c70lo",
        "d_c70lo",
        "ours_c70hi",
        "em_c70hi",
        "d_c70hi",
        "ours_conc70",
        "em_conc70",
        "d_conc70",
    ]
    rows = []
    acc = {
        k: []
        for k in (
            "d_profit",
            "d_avg",
            "bias_avg_pct",
            "d_conc90",
            "d_conc70",
            "d_c90lo",
            "d_c90hi",
        )
    }
    for d in common:
        o, e = ours[d], em[d]
        d_profit = o["profit_ratio"] - e["profit_ratio"]
        d_avg = o["avg_cost"] - e["avg_cost"]
        bias_avg = _bias_pct(o["avg_cost"], e["avg_cost"])
        d_c90lo = o["cost90_low"] - e["cost90_low"]
        d_c90hi = o["cost90_high"] - e["cost90_high"]
        d_conc90 = o["concentration90"] - e["concentration90"]
        d_c70lo = o["cost70_low"] - e["cost70_low"]
        d_c70hi = o["cost70_high"] - e["cost70_high"]
        d_conc70 = o["concentration70"] - e["concentration70"]
        row = {
            "date": d,
            "ours_profit": round(o["profit_ratio"], 6),
            "em_profit": round(e["profit_ratio"], 6),
            "d_profit": round(d_profit, 6),
            "bias_profit_pp": round(d_profit * 100, 4),
            "ours_avg": round(o["avg_cost"], 4),
            "em_avg": round(e["avg_cost"], 4),
            "d_avg": round(d_avg, 4),
            "bias_avg_pct": None if bias_avg is None else round(bias_avg, 4),
            "ours_c90lo": round(o["cost90_low"], 4),
            "em_c90lo": round(e["cost90_low"], 4),
            "d_c90lo": round(d_c90lo, 4),
            "ours_c90hi": round(o["cost90_high"], 4),
            "em_c90hi": round(e["cost90_high"], 4),
            "d_c90hi": round(d_c90hi, 4),
            "ours_conc90": round(o["concentration90"], 6),
            "em_conc90": round(e["concentration90"], 6),
            "d_conc90": round(d_conc90, 6),
            "ours_c70lo": round(o["cost70_low"], 4),
            "em_c70lo": round(e["cost70_low"], 4),
            "d_c70lo": round(d_c70lo, 4),
            "ours_c70hi": round(o["cost70_high"], 4),
            "em_c70hi": round(e["cost70_high"], 4),
            "d_c70hi": round(d_c70hi, 4),
            "ours_conc70": round(o["concentration70"], 6),
            "em_conc70": round(e["concentration70"], 6),
            "d_conc70": round(d_conc70, 6),
        }
        rows.append(row)
        acc["d_profit"].append(d_profit)
        acc["d_avg"].append(d_avg)
        if bias_avg is not None:
            acc["bias_avg_pct"].append(bias_avg)
        acc["d_conc90"].append(d_conc90)
        acc["d_conc70"].append(d_conc70)
        acc["d_c90lo"].append(d_c90lo)
        acc["d_c90hi"].append(d_c90hi)

    with diff_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    last = rows[-1]
    summary = {
        "code": args.code,
        "float_shares": float_shares,
        "lookback": args.lookback,
        "overlap_days": len(common),
        "range": [common[0], common[-1]],
        "baseline": "akshare.stock_cyq_em (East Money CYQ; TDX has no local chip file)",
        "note": (
            "通达信界面筹码/WINNER/COST 无本地可解析文件；"
            "东财 CYQ 为公开可复现同族基准。差别=我方−东财。"
        ),
        "latest": {
            "date": last["date"],
            "profit_ours_em": [last["ours_profit"], last["em_profit"]],
            "avg_cost_ours_em": [last["ours_avg"], last["em_avg"]],
            "conc90_ours_em": [last["ours_conc90"], last["em_conc90"]],
            "d_profit_pp": last["bias_profit_pp"],
            "d_avg": last["d_avg"],
            "bias_avg_pct": last["bias_avg_pct"],
            "d_conc90": last["d_conc90"],
        },
        "mae": {
            "profit_ratio": _mae(acc["d_profit"]),
            "avg_cost": _mae(acc["d_avg"]),
            "avg_cost_bias_pct": _mae(acc["bias_avg_pct"]),
            "concentration90": _mae(acc["d_conc90"]),
            "concentration70": _mae(acc["d_conc70"]),
            "cost90_low": _mae(acc["d_c90lo"]),
            "cost90_high": _mae(acc["d_c90hi"]),
        },
        "diff_csv": str(diff_path),
    }
    summary_path = out_dir / f"chip_diff_em_{bare}_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n== 最近5日 ==")
    for r in rows[-5:]:
        print(
            f"  {r['date']}  获利盘 Δ={r['bias_profit_pp']:+.2f}pp "
            f"均成本 Δ={r['d_avg']:+.3f}({r['bias_avg_pct']:+.2f}%) "
            f"conc90 Δ={r['d_conc90']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
