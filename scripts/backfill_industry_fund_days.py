"""按交易日回补东财行业/概念资金日快照到 home/data/sectors。

RPT_INDUSTRY_FUNDFLOW / RPT_CONCEPT_FUNDFLOW 支持 TRADE_DATE 精确过滤。
缺日文件会写出 industry_YYYYMMDD.json / concept_YYYYMMDD.json（资金字段齐全；
涨跌家数等 push2 字段留空，不影响题材资金热力挂接）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"
SECTORS = ROOT / "home" / "data" / "sectors"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _to_f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _fetch_report(report: str, ymd: str) -> list[dict]:
    filt = "(TRADE_DATE='" + ymd + "')"
    p = {
        "reportName": report,
        "columns": "ALL",
        "pageNumber": 1,
        "pageSize": 500,
        "source": "WEB",
        "client": "WEB",
        "filter": filt,
        "sortColumns": "NET_INFLOW",
        "sortTypes": -1,
    }
    url = EM + "?" + urllib.parse.urlencode(p)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as r:
        d = json.loads(r.read().decode())
    if not d.get("success"):
        return []
    return list((d.get("result") or {}).get("data") or [])


def _row_to_item(row: dict) -> dict[str, Any]:
    return {
        "code": row.get("BOARD_CODE") or "",
        "name": row.get("BOARD_NAME") or "",
        "pct": _to_f(row.get("CHANGE_RATE")),
        "amount": None,
        "turnover": None,
        "turnover_rate": None,
        "up_count": None,
        "down_count": None,
        "flat_count": None,
        "net_inflow": _to_f(row.get("NET_INFLOW")),
        "inflow_ratio": _to_f(row.get("NET_INFLOW_RATIO")),
        "super_inflow": _to_f(row.get("SUPERDEAL_NET")),
        "super_ratio": _to_f(row.get("SUPERDEAL_NET_RATIO")),
        "big_inflow": _to_f(row.get("BIGDEAL_NET")),
        "big_ratio": _to_f(row.get("BIGDEAL_NET_RATIO")),
        "mid_inflow": _to_f(row.get("MIDDEAL_NET")),
        "mid_ratio": _to_f(row.get("MIDDEAL_NET_RATIO")),
        "small_inflow": _to_f(row.get("SMALLDEAL_NET")),
        "small_ratio": _to_f(row.get("SMALLDEAL_NET_RATIO")),
        "lead_stock": row.get("MAX_NETINFLOW_SEC") or row.get("SECURITY_NAME") or "",
        "lead_pct": None,
    }


def _save(kind: str, ymd: str, items: list[dict], *, force: bool) -> str | None:
    d8 = ymd.replace("-", "")[:8]
    path = SECTORS / f"{kind}_{d8}.json"
    if path.is_file() and not force:
        return None
    payload = {"trade_date": ymd[:10], "items": items, "source": "em_rpt_backfill"}
    SECTORS.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return str(path)


def backfill_days(
    dates: list[str],
    *,
    kinds: tuple[str, ...] = ("industry", "concept"),
    force: bool = False,
    sleep_s: float = 0.25,
) -> dict[str, Any]:
    written: list[str] = []
    skipped: list[str] = []
    empty: list[str] = []
    report_map = {
        "industry": "RPT_INDUSTRY_FUNDFLOW",
        "concept": "RPT_CONCEPT_FUNDFLOW",
    }
    for ymd in dates:
        ymd = str(ymd)[:10]
        if len(ymd) < 10:
            continue
        for kind in kinds:
            d8 = ymd.replace("-", "")[:8]
            path = SECTORS / f"{kind}_{d8}.json"
            if path.is_file() and not force:
                skipped.append(path.name)
                continue
            rows = _fetch_report(report_map[kind], ymd)
            time.sleep(sleep_s)
            items = [_row_to_item(r) for r in rows if r.get("BOARD_NAME")]
            if not items:
                empty.append(f"{kind}_{d8}")
                continue
            out = _save(kind, ymd, items, force=True)
            if out:
                written.append(Path(out).name)
                print(f"  wrote {Path(out).name} n={len(items)}", flush=True)
    return {
        "written": written,
        "skipped": skipped,
        "empty": empty,
        "n_written": len(written),
    }


def _default_window() -> list[str]:
    """从现有 persistence 窗或近 30 个交易日推断。"""
    try:
        from deploy import theme_radar as tr

        ladders = tr.list_ladder_dates(limit=40)
        return [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in ladders[-30:]]
    except Exception:
        return []


def main() -> int:
    ap = argparse.ArgumentParser(description="回补行业/概念资金日快照")
    ap.add_argument("--from", dest="d_from", default="", help="起始 YYYY-MM-DD")
    ap.add_argument("--to", dest="d_to", default="", help="结束 YYYY-MM-DD")
    ap.add_argument("--dates", default="", help="逗号分隔日期")
    ap.add_argument("--industry-only", action="store_true")
    ap.add_argument("--concept-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--missing-window", action="store_true", help="只补 persistence 窗内缺失日"
    )
    args = ap.parse_args()

    kinds: tuple[str, ...]
    if args.industry_only:
        kinds = ("industry",)
    elif args.concept_only:
        kinds = ("concept",)
    else:
        kinds = ("industry", "concept")

    dates: list[str] = []
    if args.dates:
        dates = [x.strip() for x in args.dates.split(",") if x.strip()]
    elif args.d_from and args.d_to:
        from datetime import datetime, timedelta

        cur = datetime.strptime(args.d_from[:10], "%Y-%m-%d").date()
        end = datetime.strptime(args.d_to[:10], "%Y-%m-%d").date()
        while cur <= end:
            if cur.weekday() < 5:
                dates.append(cur.isoformat())
            cur += timedelta(days=1)
    elif args.missing_window:
        payload = (
            ROOT / "outputs" / "theme_path_vote" / "theme_persistence_month.json"
        )
        win = []
        if payload.is_file():
            with payload.open(encoding="utf-8") as f:
                win = list(json.load(f).get("dates") or [])
        if not win:
            win = _default_window()
        for ymd in win:
            d8 = ymd.replace("-", "")[:8]
            need = False
            for kind in kinds:
                if not (SECTORS / f"{kind}_{d8}.json").is_file():
                    need = True
                    break
            if need:
                dates.append(ymd[:10])
    else:
        dates = _default_window()

    print(f"backfill {len(dates)} days kinds={kinds}", flush=True)
    meta = backfill_days(dates, kinds=kinds, force=args.force)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return 0 if meta["n_written"] or meta["skipped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
