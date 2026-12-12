#!/usr/bin/env python3
"""东财涨停池 → 本仓 lianban_ladder / zt_reason（补 TDX 日线空窗）。

用法：
  python scripts/em_zt_ladder.py --date 20261119
  python scripts/em_zt_ladder.py --date 2026-11-19 --out outputs/lianban
  python scripts/em_zt_ladder.py --from-date 20261019 --to-date 20261125 \
      --out outputs/lianban/em_hybk
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

ZT_URL = "https://push2ex.eastmoney.com/getTopicZTPool"
UT = "7eea3edcaed734bea9cbfc24409ed989"
FIELDS = [
    "date",
    "lbts",
    "code",
    "name",
    "market",
    "board",
    "limit_pct",
    "close",
    "prev_close",
    "pct_chg",
    "limit_price",
    "board_type",
    "amount_wan",
    "float_mv_yi",
    "turnover_pct",
    "streak_chg_pct",
    "fde",
    "first_zt_time",
    "last_zt_time",
    "break_count",
    "theme",
    "source",
]
REASON_FIELDS = ["date", "code", "reason", "theme", "source"]


def _d8(s: str) -> str:
    d = str(s or "").replace("-", "")[:8]
    if len(d) != 8 or not d.isdigit():
        raise SystemExit(f"bad date: {s}")
    return d


def _ymd(d8: str) -> str:
    return f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"


def _market(code: str) -> str:
    if code.startswith(("5", "6", "9")):
        return "sh"
    if code.startswith(("4", "8")):
        return "bj"
    return "sz"


def _board(code: str, name: str) -> tuple[str, float]:
    if code.startswith(("688", "689")):
        return "科创板", 20.0
    if code.startswith(("300", "301")):
        return "创业板", 20.0
    if code.startswith(("8", "4")):
        return "北交所", 30.0
    if "ST" in (name or "").upper():
        return "主板ST", 5.0
    return "主板", 10.0


def _hhmmss(v) -> str:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    s = f"{n:06d}"
    return f"{s[:2]}:{s[2:4]}:{s[4:6]}"


def fetch_zt_pool(date8: str) -> list[dict]:
    q = urllib.parse.urlencode(
        {
            "ut": UT,
            "dpt": "wz.ztzt",
            "Pageindex": 0,
            "pagesize": 10000,
            "sort": "fbt:asc",
            "date": date8,
        }
    )
    req = urllib.request.Request(
        ZT_URL + "?" + q,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://quote.eastmoney.com/ztb/detail",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.loads(r.read().decode("utf-8", "replace"))
    data = payload.get("data") or {}
    pool = data.get("pool") or []
    if not isinstance(pool, list):
        return []
    return pool


def _pool_liquidity_fields(item: dict, hs: float) -> dict:
    # 封单额：东财 fund 多为元；本仓 fde 原为空，写入万元便于展示
    fund = float(item.get("fund") or 0)
    fde = round(fund / 1e4, 2) if fund else ""
    amount = float(item.get("amount") or 0)  # 常见为元
    amount_wan = round(amount / 1e4, 2) if amount else ""
    hs = float(item.get("hs") or 0)
    # 东财 hs=换手%；落盘供持续主线；并可反推流通市值（亿）
    turnover_pct = round(hs, 4) if hs > 0 else ""
    float_mv_yi = ""
    if hs > 0 and amount > 0:
        float_mv_yi = round(amount / (hs / 100.0) / 1e8, 4)
    return {
        "amount_wan": amount_wan,
        "float_mv_yi": float_mv_yi,
        "turnover_pct": turnover_pct,
        "fde": fde,
    }


def _pool_item_to_row(item: dict, ymd: str) -> dict | None:
    code = str(item.get("c") or "").zfill(6)[-6:]
    if not code.isdigit():
        return None
    name = str(item.get("n") or "").strip()
    close = float(item.get("p") or 0) / 1000.0
    pct = float(item.get("zdp") or 0)
    lbts = int(item.get("lbc") or 1)
    board, lim = _board(code, name)
    theme = str(item.get("hybk") or "").strip()
    hs = float(item.get("hs") or 0)
    return {
        "date": ymd,
        "lbts": lbts,
        "code": code,
        "name": name,
        "market": _market(code),
        "board": board,
        "limit_pct": lim,
        "close": round(close, 3) if close else "",
        "prev_close": "",
        "pct_chg": round(pct, 3) if pct else "",
        "limit_price": round(close, 3) if close else "",
        "board_type": "换手板" if hs >= 1 else "一字板",
        **_pool_liquidity_fields(item, hs),
        "streak_chg_pct": "",
        "first_zt_time": _hhmmss(item.get("fbt")),
        "last_zt_time": _hhmmss(item.get("lbt")),
        "break_count": item.get("zbc") if item.get("zbc") is not None else "",
        "theme": theme,
        "source": "em_zt_pool",
    }


def pool_to_rows(pool: list[dict], date8: str) -> tuple[list[dict], list[dict]]:
    ymd = _ymd(date8)
    ladder: list[dict] = []
    reasons: list[dict] = []
    for item in pool:
        row = _pool_item_to_row(item, ymd)
        if row is None:
            continue
        ladder.append(row)
        if row["theme"]:
            # 行业板块作粗标签；事件树后续可用更细原因覆盖
            reasons.append(
                {
                    "date": ymd,
                    "code": row["code"],
                    "reason": row["theme"],
                    "theme": row["theme"],
                    "source": "em_zt_pool",
                }
            )
    ladder.sort(key=lambda r: (-int(r["lbts"]), r["code"]))
    return ladder, reasons


def _write_csv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _write_one(out_dir: str | Path, d8: str, *, latest: bool = False) -> dict:
    from collections import Counter

    out = Path(out_dir)
    pool = fetch_zt_pool(d8)
    ladder, reasons = pool_to_rows(pool, d8)
    ladder_path = out / f"lianban_ladder_{d8}.csv"
    reason_path = out / f"zt_reason_{d8}.csv"
    if not ladder:
        # 不落空文件，避免 --skip-existing 误跳过
        return {
            "ok": False,
            "date": _ymd(d8),
            "zt_n": 0,
            "ladder": str(ladder_path),
            "zt_reason": str(reason_path),
            "max_lbts": 0,
            "error": "empty zt pool",
        }
    _write_csv(ladder_path, ladder, FIELDS)
    _write_csv(reason_path, reasons, REASON_FIELDS)
    if latest:
        _write_csv(out / "lianban_ladder_latest.csv", ladder, FIELDS)
    cnt = Counter(int(r["lbts"]) for r in ladder)
    groups = [
        {
            "lbts": k,
            "count": cnt[k],
            "promote_rate": "",
            "prev_denom": "",
            "stocks": "|".join(
                f"{r['code']}{r['name']}" for r in ladder if int(r["lbts"]) == k
            )[:500],
        }
        for k in sorted(cnt, reverse=True)
    ]
    gpath = out / f"lianban_groups_{d8}.csv"
    _write_csv(
        gpath,
        groups,
        ["lbts", "count", "promote_rate", "prev_denom", "stocks"],
    )
    return {
        "ok": bool(ladder),
        "date": _ymd(d8),
        "zt_n": len(ladder),
        "ladder": str(ladder_path),
        "zt_reason": str(reason_path),
        "groups": str(gpath),
        "max_lbts": max((int(r["lbts"]) for r in ladder), default=0),
    }


def _iter_dates(start8: str, end8: str) -> list[str]:
    cur = datetime.strptime(start8, "%Y%m%d")
    end = datetime.strptime(end8, "%Y%m%d")
    out: list[str] = []
    while cur <= end:
        out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="东财涨停池 → lianban_ladder")
    ap.add_argument("--date", default="", help="YYYYMMDD 或 YYYY-MM-DD（单日）")
    ap.add_argument("--from-date", default="", help="区间起点 YYYYMMDD")
    ap.add_argument("--to-date", default="", help="区间终点 YYYYMMDD")
    ap.add_argument(
        "--out",
        default=str(_REPO / "outputs" / "lianban"),
        help="输出目录",
    )
    ap.add_argument(
        "--latest", action="store_true", help="同时写 lianban_ladder_latest.csv"
    )
    ap.add_argument(
        "--skip-existing", action="store_true", help="已有 ladder CSV 则跳过"
    )
    ap.add_argument("--sleep", type=float, default=0.35, help="区间拉取间隔秒")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_date or args.to_date:
        if not (args.from_date and args.to_date):
            raise SystemExit("区间模式需要同时提供 --from-date 与 --to-date")
        dates = _iter_dates(_d8(args.from_date), _d8(args.to_date))
        results = []
        for i, d8 in enumerate(dates, 1):
            path = out_dir / f"lianban_ladder_{d8}.csv"
            if (
                args.skip_existing
                and path.is_file()
                and path.stat().st_size > 32
            ):
                print(f"[{i}/{len(dates)}] skip {d8}")
                continue
            try:
                meta = _write_one(out_dir, d8, latest=False)
                print(
                    f"[{i}/{len(dates)}] {_ymd(d8)} "
                    f"zt={meta['zt_n']} max={meta['max_lbts']}"
                )
                results.append(meta)
            except Exception as exc:  # noqa: BLE001 — 区间拉取容错单日失败
                print(f"[{i}/{len(dates)}] FAIL {d8}: {exc}")
                results.append({"ok": False, "date": _ymd(d8), "error": str(exc)})
            if args.sleep > 0 and i < len(dates):
                time.sleep(args.sleep)
        ok_n = sum(1 for r in results if r.get("ok"))
        print(
            json.dumps(
                {"ok": ok_n > 0, "days": len(dates), "ok_n": ok_n, "out": args.out},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if ok_n else 2

    if not args.date:
        raise SystemExit("请提供 --date 或 --from-date/--to-date")
    meta = _write_one(out_dir, _d8(args.date), latest=args.latest)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0 if meta.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
