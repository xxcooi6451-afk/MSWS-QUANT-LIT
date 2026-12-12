"""Trading-day entry for the after-close TDX/StockDB theme pipeline.

Recommended Windows Task Scheduler time: 19:30 Asia/Shanghai, after the
StockDB moneyflow table's documented 19:00 update. The existing 18:00 market
snapshot task is intentionally unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.store.trade_calendar import DEFAULT_CN_CALENDAR  # noqa: E402
from scripts import stockdb_supervisor  # noqa: E402
from scripts import theme_close_acceptance as acceptance  # noqa: E402
from scripts import theme_close_pipeline as pipeline  # noqa: E402

_CN_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
LOCK_PATH = _REPO / "logs" / "theme_close" / "theme_close.lock"


def _today() -> date:
    return datetime.now(_CN_TZ).date()


def _d8(value: str) -> str:
    raw = str(value).replace("-", "")
    if len(raw) != 8 or not raw.isdigit():
        raise ValueError(f"invalid trade date: {value!r}")
    return datetime.strptime(raw, "%Y%m%d").strftime("%Y%m%d")


def _acquire_lock(path: Path) -> BinaryIO | None:
    """Acquire an OS-managed non-blocking lock; no stale-file detection needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _release_lock(handle: BinaryIO) -> None:
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        handle.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="显式交易日 YYYYMMDD 或 YYYY-MM-DD")
    parser.add_argument("--stockdb-home", help="覆盖 STOCKDB_HOME")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的参数")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    reference_today = _today()
    try:
        if args.date:
            d8 = _d8(args.date)
        else:
            today = reference_today
            if not DEFAULT_CN_CALENDAR.is_trading_day(today):
                print(json.dumps({
                    "ok": True,
                    "status": "skipped",
                    "reason": "non_trading_day",
                    "trade_date": today.isoformat(),
                    "ranking_integration": "disabled",
                }, ensure_ascii=False, indent=2))
                return 0
            d8 = today.strftime("%Y%m%d")
    except ValueError as exc:
        print(json.dumps({
            "ok": False,
            "error": str(exc),
            "ranking_integration": "disabled",
        }, ensure_ascii=False, indent=2))
        return 1

    execution_mode = (
        "recovered_offline"
        if d8 < reference_today.strftime("%Y%m%d")
        else "scheduled"
    )
    pipeline_argv = ["--date", d8]
    if args.stockdb_home:
        pipeline_argv.extend(["--stockdb-home", args.stockdb_home])
    if args.dry_run:
        print(json.dumps({
            "ok": True,
            "status": "dry_run",
            "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
            "execution_mode": execution_mode,
            "stockdb_home": args.stockdb_home or os.getenv("STOCKDB_HOME") or None,
            "pipeline_argv": pipeline_argv,
            "ranking_integration": "disabled",
        }, ensure_ascii=False, indent=2))
        return 0

    lock = _acquire_lock(LOCK_PATH)
    if lock is None:
        print(json.dumps({
            "ok": False,
            "status": "blocked",
            "reason": "already_running",
            "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
            "ranking_integration": "disabled",
        }, ensure_ascii=False, indent=2))
        return 1
    try:
        supervision = stockdb_supervisor.ensure_stockdb_running(
            args.stockdb_home or os.getenv("STOCKDB_HOME", ""),
            os.getenv("STOCKDB_HOST", "127.0.0.1") or "127.0.0.1",
            os.getenv("STOCKDB_PORT", "7899"),
        )
        if not supervision["ok"]:
            print(json.dumps({
                "ok": False,
                "status": "failed",
                "step": "stockdb_supervision",
                "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
                "execution_mode": execution_mode,
                "stockdb": supervision,
                "ranking_integration": "disabled",
            }, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({
            "ok": True,
            "status": "stockdb_ready",
            "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
            "execution_mode": execution_mode,
            "stockdb": supervision,
            "ranking_integration": "disabled",
        }, ensure_ascii=False, indent=2))

        pipeline_exit = pipeline.main(pipeline_argv)
        if pipeline_exit != 0:
            return pipeline_exit
        return acceptance.main([
            "--date", d8,
            "--execution-mode", execution_mode,
        ])
    finally:
        _release_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
