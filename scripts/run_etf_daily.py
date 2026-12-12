#!/usr/bin/env python3
"""ETF / 资金日更调度入口。

用法:
  python scripts/run_etf_daily.py                 # 跑全部已注册策略
  python scripts/run_etf_daily.py --list
  python scripts/run_etf_daily.py --jobs capital_flow_etf --force
  python scripts/run_etf_daily.py --asof 2026-12-09

新增策略：在 quant/analysis/etf_daily_jobs.py 里 register。
NOT_REAL_INTENT。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.etf_daily_jobs import list_jobs, run_jobs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Run registered ETF/capital daily persist jobs")
    ap.add_argument("--asof", default=None, help="YYYY-MM-DD")
    ap.add_argument(
        "--jobs",
        default="",
        help="逗号分隔 job id；空=全部（见 --list）",
    )
    ap.add_argument("--list", action="store_true", help="列出已注册日更策略")
    ap.add_argument("--force", action="store_true", help="覆盖已有 daily/YYYYMMDD.json")
    ap.add_argument("--no-nav", action="store_true", help="不补拉净值史")
    ap.add_argument("--no-snapshot", action="store_true", help="不重算 capital_flow snapshot")
    ap.add_argument("--sleep", type=float, default=0.25)
    args = ap.parse_args()

    if args.list:
        rows = [
            {"id": j.id, "title": j.title, "description": j.description}
            for j in list_jobs()
        ]
        print(json.dumps({"ok": True, "jobs": rows}, ensure_ascii=False, indent=2))
        return 0

    ids = [x.strip() for x in str(args.jobs or "").split(",") if x.strip()]
    out = run_jobs(
        ids or None,
        asof=args.asof,
        force=bool(args.force),
        fetch_nav=not bool(args.no_nav),
        rebuild_snapshot=not bool(args.no_snapshot),
        sleep_s=float(args.sleep),
    )
    # 精简打印，避免把整份 snapshot 打出来
    slim_results = {}
    for jid, r in (out.get("results") or {}).items():
        if not isinstance(r, dict):
            slim_results[jid] = r
            continue
        slim_results[jid] = {
            k: r.get(k)
            for k in (
                "ok",
                "skipped",
                "reason",
                "asof",
                "path",
                "item_n",
                "shares_n",
                "gap_n",
                "error",
            )
            if k in r
        }
    print(
        json.dumps(
            {
                "ok": out.get("ok"),
                "asof": out.get("asof"),
                "jobs": out.get("jobs"),
                "results": slim_results,
                "errors": out.get("errors") or [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
