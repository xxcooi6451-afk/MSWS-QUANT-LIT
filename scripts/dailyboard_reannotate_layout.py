#!/usr/bin/env python3
"""对已落盘评分板重跑排序 + reliability / hitrate_policy，不重跑批研。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.dailyboard_hitrate_policy import (
    CALIBRATION_REPORT,
    CALIB_WINNER,
    DEFAULT_HOLD_DAYS,
    EXEC_WINNER,
    HOLD_DAYS_MAX,
    HOLD_FALLBACK,
    HOLD_HORIZON_REPORT,
    HOLD_WINNER,
    LAYOUT_WINNER,
    MULTIWINDOW_REPORT,
    POSITIVE_RETURN_WATCH,
    T1_EXIT_DEFAULT,
    T1_EXIT_FOCUS,
    T1_EXIT_MAX,
    T1_HOLD_REPORT,
    VERSION,
    WINNER_ID,
    board_reliability,
    sort_board_rows,
)
from quant.analysis.research_daily import (
    annotate_board_freshness,
    load_daily_board,
    save_daily_board,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    args = ap.parse_args()
    board = load_daily_board(args.asof, fallback_latest=True)
    if not board or not board.get("items"):
        print("no board", flush=True)
        return 1
    items = list(board["items"])
    sort_board_rows(items)
    asof = str(board.get("asof") or "")[:10]
    board["items"] = items
    board["reliability"] = board_reliability(items, asof=asof)
    board["hitrate_policy"] = {
        "version": VERSION,
        "winner_id": WINNER_ID,
        "layout_winner": LAYOUT_WINNER,
        "calib_winner": CALIB_WINNER,
        "exec_winner": EXEC_WINNER,
        "hold_winner": HOLD_WINNER,
        "hold_fallback": HOLD_FALLBACK,
        "t1_exit_focus": T1_EXIT_FOCUS,
        "t1_exit_default": T1_EXIT_DEFAULT,
        "t1_exit_max": T1_EXIT_MAX,
        "default_hold_days": DEFAULT_HOLD_DAYS,
        "hold_days_max": HOLD_DAYS_MAX,
        "multiwindow_report": MULTIWINDOW_REPORT,
        "calibration_report": CALIBRATION_REPORT,
        "hold_horizon_report": HOLD_HORIZON_REPORT,
        "t1_hold_report": T1_HOLD_REPORT,
        "positive_return_watch": list(POSITIVE_RETURN_WATCH),
        "note": "连3∩甜区→T+1开盘卖；一般甜区→T+1收盘卖；最多T+2收",
    }
    board["cached"] = False
    board = annotate_board_freshness(board) or board
    path = save_daily_board(board)
    print(
        json.dumps(
            {
                "ok": True,
                "path": str(path),
                "asof": asof,
                "n": len(items),
                "version": VERSION,
                "hold_winner": HOLD_WINNER,
                "t1_exit_focus": T1_EXIT_FOCUS,
                "t1_exit_default": T1_EXIT_DEFAULT,
                "mode": board["reliability"].get("board_mode"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
