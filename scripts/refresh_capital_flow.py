#!/usr/bin/env python3
"""刷新 ETF 净申赎 + 北上/南下资金缓存。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.capital_flow import refresh_capital_flow


def main() -> int:
    ap = argparse.ArgumentParser(description="Refresh ETF / HSGT capital flow store")
    ap.add_argument("--asof", default=None, help="YYYY-MM-DD")
    ap.add_argument("--fetch-nav", action="store_true", help="逐只拉近一年净值（较慢）")
    ap.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help=">0 时先按日回填沪市份额（约一年用 400），再刷新当日；较慢",
    )
    ap.add_argument("--sleep", type=float, default=0.35)
    args = ap.parse_args()
    snap = refresh_capital_flow(
        asof=args.asof,
        fetch_nav=bool(args.fetch_nav),
        sleep_s=float(args.sleep),
        backfill_days=int(args.backfill_days or 0),
    )
    print(
        json.dumps(
            {
                "ok": snap.get("ok"),
                "asof": snap.get("asof"),
                "window": snap.get("window"),
                "kpi": snap.get("kpi"),
                "backfill": snap.get("backfill"),
                "etf_n": len((snap.get("etf") or {}).get("table") or []),
                "industry_n": len((snap.get("etf") or {}).get("table_industry") or []),
                "series_n": len((snap.get("etf") or {}).get("series_total") or []),
                "industry_series_n": len((snap.get("etf") or {}).get("series_industry") or []),
                "source_gap": (snap.get("source_gap") or [])[:12],
                "gap_n": len(snap.get("source_gap") or []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if snap.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
