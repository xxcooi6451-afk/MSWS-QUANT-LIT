"""CLI：题材主线 → 多角色日更评分板。

用法:
  python scripts/run_research_daily.py
  python scripts/run_research_daily.py --force --limit 80
  python scripts/run_research_daily.py --asof 2026-11-28
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="主线批研日更评分板")
    parser.add_argument("--asof", default=None, help="交易日 YYYY-MM-DD")
    parser.add_argument(
        "--limit", type=int, default=80, help="候选上限（主线+交接全池）"
    )
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [research_daily] %(levelname)s %(message)s",
    )

    from quant.analysis.research_daily import run_daily_board
    from quant.data.providers.tdx_local import read_day_bars
    from quant.services.multi_role_research import run_research_once

    def bars_fn(symbol, start, end):
        return read_day_bars(symbol, str(start)[:10], str(end)[:10]) or []

    def research_fn(symbol, theme_ctx):
        return run_research_once(
            symbol, bars_fn=bars_fn, theme_ctx=theme_ctx, llm_router=None,
        )

    board = run_daily_board(
        date=args.asof,
        limit=args.limit,
        research_fn=research_fn,
        force=args.force,
    )
    print(json.dumps({
        "ok": board.get("ok"),
        "asof": board.get("asof"),
        "n": board.get("n"),
        "cached": board.get("cached"),
        "elapsed_sec": board.get("elapsed_sec"),
        "path": board.get("path"),
        "top": [
            {
                "symbol": r.get("symbol"),
                "theme": r.get("theme_name"),
                "composite": r.get("composite"),
                "action": r.get("strategy_action"),
            }
            for r in (board.get("items") or [])[:5]
        ],
        "errors": board.get("errors") or [],
    }, ensure_ascii=False, indent=2))
    return 0 if board.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
