#!/usr/bin/env python3
"""回填沪市 ETF 一年份额并重算净申赎（一年柱图）。NOT_REAL_INTENT。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.capital_flow import backfill_etf_share_history


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill ~1y SSE ETF shares for capital flow charts")
    ap.add_argument("--asof", default=None)
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--sleep", type=float, default=0.25)
    args = ap.parse_args()
    snap = backfill_etf_share_history(
        asof=args.asof,
        days=int(args.days),
        sleep_s=float(args.sleep),
    )
    etf = snap.get("etf") or {}
    print(
        json.dumps(
            {
                "ok": snap.get("ok"),
                "asof": snap.get("asof"),
                "backfill": snap.get("backfill"),
                "series_total_n": len(etf.get("series_total") or []),
                "series_industry_n": len(etf.get("series_industry") or []),
                "kpi_etf": (snap.get("kpi") or {}).get("etf_creation"),
                "kpi_industry": (snap.get("kpi") or {}).get("etf_industry"),
                "gap_n": len(snap.get("source_gap") or []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if snap.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
