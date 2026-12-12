#!/usr/bin/env python3
"""日批：按契约写入 outputs/theme_daily/YYYYMMDD/（数据与代码分离）。

契约文件：
  industry_board.json  — 东财 hybk 行业涨停日榜（甘特 asof TopN 名次矩阵用）
  meta.json            — 当日产物清单与来源

读端（API / 持续度页）只 load，不在请求路径拉网或重建。

用法：
  python scripts/build_theme_daily.py --date 20261124
  python scripts/build_theme_daily.py --start 20261026 --end 20261124
  python scripts/build_theme_daily.py --date 20261124 --force
  python scripts/build_theme_daily.py --migrate-legacy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402


def _d8(s: str) -> str:
    d = str(s or "").replace("-", "")[:8]
    if len(d) != 8 or not d.isdigit():
        raise SystemExit(f"bad date: {s}")
    return d


def _migrate_legacy() -> dict:
    """把旧 industry_boards/industry_board_*.json 迁到 theme_daily/。"""
    n = 0
    legacy_dir = Path(tr.INDUSTRY_BOARD_DIR)
    if not legacy_dir.is_dir():
        return {"migrated": 0}
    for legacy_path in legacy_dir.iterdir():
        name = legacy_path.name
        if not (name.startswith("industry_board_") and name.endswith(".json")):
            continue
        d8 = name[len("industry_board_") : -5]
        if len(d8) != 8 or not d8.isdigit():
            continue
        daily = tr.industry_board_daily_path(d8)
        if Path(daily).is_file():
            continue
        board = tr.load_industry_board(d8)
        if not board:
            continue
        tr.save_industry_board(d8, board)
        tr.write_theme_daily_meta(
            d8,
            {
                "ok": bool(board.get("items")) and not board.get("missing"),
                "artifacts": {"industry_board": daily},
                "source": board.get("source"),
                "item_n": len(board.get("items") or []),
                "migrated_from": "industry_boards",
            },
        )
        n += 1
        print(f"[migrate] {d8} → {daily}")
    return {"migrated": n}


def _build_one(
    d8: str,
    *,
    force: bool,
    fetch_em: bool,
    code_ind: dict[str, str] | None,
) -> dict:
    daily = tr.industry_board_daily_path(d8)
    if (not force) and Path(daily).is_file():
        cached = tr.load_industry_board(d8) or {}
        if cached.get("items") and not cached.get("missing"):
            tr.write_theme_daily_meta(
                d8,
                {
                    "ok": True,
                    "skipped": True,
                    "artifacts": {"industry_board": daily},
                    "source": cached.get("source"),
                    "item_n": len(cached.get("items") or []),
                },
            )
            return {
                "date": d8,
                "status": "skip",
                "item_n": len(cached.get("items") or []),
                "source": cached.get("source"),
                "path": daily,
            }

    board = tr.build_and_save_industry_board(d8, code_ind=code_ind, fetch_em=fetch_em)
    items = board.get("items") or []
    ok = bool(items) and not board.get("missing")
    path = tr.industry_board_daily_path(d8)
    tr.write_theme_daily_meta(
        d8,
        {
            "ok": ok,
            "artifacts": {"industry_board": path},
            "source": board.get("source"),
            "item_n": len(items),
            "map_miss": board.get("map_miss"),
            "ladder_n": board.get("ladder_n"),
        },
    )
    return {
        "date": d8,
        "status": "ok" if ok else "empty",
        "item_n": len(items),
        "source": board.get("source"),
        "path": path,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="写入 theme_daily 日契约数据")
    ap.add_argument("--date", default=None, help="单日 YYYYMMDD")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--force", action="store_true", help="强制重建覆盖")
    ap.add_argument(
        "--no-fetch",
        action="store_true",
        help="不请求东财（仅本地天梯+成分映射）",
    )
    ap.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="把旧 industry_boards 迁到 theme_daily 后退出",
    )
    args = ap.parse_args(argv)

    if args.migrate_legacy:
        print(json.dumps(_migrate_legacy(), ensure_ascii=False))
        return 0

    if args.date:
        dates = [_d8(args.date)]
    else:
        start = _d8(args.start or "20261026")
        end = _d8(args.end or "20261124")
        all_l = tr.list_ladder_dates(limit=200)
        dates = [d for d in all_l if start <= d <= end]
        if not dates:
            from datetime import datetime, timedelta

            cur = datetime.strptime(start, "%Y%m%d")
            end_dt = datetime.strptime(end, "%Y%m%d")
            dates = []
            while cur <= end_dt:
                if cur.weekday() < 5:
                    dates.append(cur.strftime("%Y%m%d"))
                cur += timedelta(days=1)

    # 先迁一次旧缓存，保证映射表能扫到历史 hybk
    _migrate_legacy()
    code_ind = tr.build_hybk_code_industry_map(dates)

    rows = []
    for d8 in dates:
        try:
            row = _build_one(
                d8,
                force=bool(args.force),
                fetch_em=not args.no_fetch,
                code_ind=code_ind,
            )
            rows.append(row)
            print(
                f"[{row['status']}] {d8} industries={row['item_n']} "
                f"src={row.get('source')} → {row.get('path')}"
            )
            if row["status"] != "skip":
                time.sleep(max(0.0, float(args.sleep)))
        except Exception as exc:
            rows.append({"date": d8, "status": "fail", "error": str(exc)})
            print(f"[fail] {d8} {exc}")
            time.sleep(max(0.2, float(args.sleep)))

    summary = {
        "ok": sum(1 for r in rows if r.get("status") in ("ok", "skip")),
        "empty": sum(1 for r in rows if r.get("status") == "empty"),
        "fail": sum(1 for r in rows if r.get("status") == "fail"),
        "n": len(dates),
        "theme_daily_dir": tr.THEME_DAILY_DIR,
        "rows": rows,
    }
    print(
        json.dumps(
            {k: summary[k] for k in ("ok", "empty", "fail", "n", "theme_daily_dir")},
            ensure_ascii=False,
        )
    )
    return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
