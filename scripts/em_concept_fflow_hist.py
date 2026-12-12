#!/usr/bin/env python3
"""东财概念板块资金日线回补 → home/data/sectors/concept_YYYYMMDD.json

数据源：push2his ``qt/stock/fflow/daykline``（secid=90.BKxxxx）。
可补 ``RPT_CONCEPT_FUNDFLOW`` 近端无历史造成的断档（adata 仅有近1/5/10日汇总，不够）。

用法：
  python scripts/em_concept_fflow_hist.py --from 2026-10-19 --to 2026-11-18
  python scripts/em_concept_fflow_hist.py --from 20261019 --to 20261118 \
      --max-boards 50  # 试跑
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

OUT_DIR = str(_REPO / "home" / "data" / "sectors")
FFLOW_URL = "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get"


def _d8(s: str) -> str:
    d = str(s or "").replace("-", "")[:8]
    if len(d) != 8 or not d.isdigit():
        raise SystemExit(f"bad date: {s}")
    return d


def _ymd(d8: str) -> str:
    return f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v in (None, "", "-"):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def latest_concept_boards(sectors_dir: str | Path = OUT_DIR) -> list[dict[str, str]]:
    """从最新 concept_*.json 取 (code, name) 列表。"""
    root = Path(sectors_dir)
    files = sorted(
        f
        for f in root.iterdir()
        if f.name.startswith("concept_2")
        and f.name.endswith(".json")
        and "concept_top" not in f.name
    )
    if not files:
        raise SystemExit(f"no concept_*.json in {sectors_dir}")
    with files[-1].open(encoding="utf-8") as f:
        payload = json.load(f)
    out = []
    for it in payload.get("items") or []:
        code = str(it.get("code") or "").strip().upper()
        name = str(it.get("name") or "").strip()
        if code.startswith("BK") and name:
            out.append({"code": code, "name": name})
    return out


def parse_fflow_klines(
    klines: list[str], *, code: str, name: str
) -> dict[str, dict[str, Any]]:
    """日线字符串 → {ymd → item}。

    口径（与当日 concept 快照核对）：
      date, 主力净流入(=net), 小单, 中单, 大单, 超大单, 各占比..., 指数点位, 涨跌幅
    """
    by: dict[str, dict[str, Any]] = {}
    for line in klines or []:
        parts = str(line).split(",")
        if len(parts) < 13:
            continue
        ymd = parts[0][:10]
        if len(ymd) < 10:
            continue
        net = _f(parts[1])
        small = _f(parts[2])
        mid = _f(parts[3])
        big = _f(parts[4])
        super_i = _f(parts[5])
        by[ymd] = {
            "code": code,
            "name": name,
            "pct": _f(parts[12], 0.0) or 0.0,
            "amount": 0.0,
            "turnover": 0.0,
            "turnover_rate": 0.0,
            "up_count": 0,
            "down_count": 0,
            "flat_count": 0,
            "net_inflow": net,
            "inflow_ratio": _f(parts[6], 0.0) or 0.0,
            "super_inflow": super_i,
            "super_ratio": _f(parts[10], 0.0) or 0.0,
            "big_inflow": big,
            "big_ratio": _f(parts[9], 0.0) or 0.0,
            "mid_inflow": mid,
            "mid_ratio": _f(parts[8], 0.0) or 0.0,
            "small_inflow": small,
            "small_ratio": _f(parts[7], 0.0) or 0.0,
            "lead_stock": "",
            "lead_pct": 0.0,
            "source": "em_fflow_hist",
            "index_close": _f(parts[11]),
        }
    return by


def fetch_board_fflow(code: str, *, timeout: float = 20.0) -> list[str]:
    code = str(code).upper()
    if not code.startswith("BK"):
        return []
    q = urllib.parse.urlencode(
        {
            "lmt": 0,
            "klt": 101,
            "fields1": "f1,f2,f3,f7",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65",
            "ut": "b2884a393a59ad64002292a3e90d46a5",
            "secid": f"90.{code}",
        }
    )
    req = urllib.request.Request(
        FFLOW_URL + "?" + q,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://data.eastmoney.com/bkzj/gn.html",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8", "replace"))
    data = payload.get("data") or {}
    return list(data.get("klines") or [])


def _merge_items(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """按 code 覆盖/追加；无 code 时按 name。返回 (items, upserted_n)。"""
    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def _key(it: dict[str, Any]) -> str:
        code = str(it.get("code") or "").strip().upper()
        if code:
            return f"c:{code}"
        name = str(it.get("name") or "").strip()
        return f"n:{name}" if name else ""

    for it in existing or []:
        if not isinstance(it, dict):
            continue
        k = _key(it)
        if not k:
            continue
        if k not in by_key:
            order.append(k)
        by_key[k] = dict(it)
    upserted = 0
    for it in incoming or []:
        if not isinstance(it, dict):
            continue
        k = _key(it)
        if not k:
            continue
        if k not in by_key:
            order.append(k)
        by_key[k] = dict(it)
        upserted += 1
    items = [by_key[k] for k in order if k in by_key]
    items.sort(key=lambda x: float(x.get("net_inflow") or 0), reverse=True)
    return items, upserted


def _select_boards(
    sectors_dir: str | Path,
    max_boards: int | None,
    codes: list[str] | None,
) -> list[dict[str, str]]:
    boards = latest_concept_boards(sectors_dir)
    if codes:
        want = {str(c).strip().upper() for c in codes if str(c).strip()}
        boards = [b for b in boards if b["code"] in want]
        # 允许只传 code：若最新快照无该板则补占位名
        have = {b["code"] for b in boards}
        for c in sorted(want - have):
            boards.append({"code": c, "name": c})
    if max_boards:
        boards = boards[: max(1, int(max_boards))]
    return boards


def _fetch_histories(
    boards: list[dict[str, str]],
    workers: int,
    sleep_s: float,
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str]]:
    hist: dict[str, dict[str, dict[str, Any]]] = {}
    errors: list[str] = []

    def _one(
        b: dict[str, str],
    ) -> tuple[str, dict[str, dict[str, Any]] | None, str | None]:
        code, name = b["code"], b["name"]
        try:
            if sleep_s > 0:
                time.sleep(sleep_s)
            kl = fetch_board_fflow(code)
            return code, parse_fflow_klines(kl, code=code, name=name), None
        except Exception as e:  # noqa: BLE001
            return code, None, f"{code}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_one, b) for b in boards]
        for fut in as_completed(futs):
            code, by, err = fut.result()
            if err:
                errors.append(err)
                continue
            if by:
                hist[code] = by
    return hist, errors


def _write_date_files(
    by_date: dict[str, list[dict[str, Any]]],
    sectors_dir: str | Path,
    *,
    overwrite: bool,
    merge: bool,
    errors: list[str],
) -> tuple[list[str], list[str], list[str], int]:
    root = Path(sectors_dir)
    written: list[str] = []
    merged: list[str] = []
    skipped: list[str] = []
    upserted_total = 0
    root.mkdir(parents=True, exist_ok=True)
    for ymd in sorted(by_date.keys()):
        d8 = ymd.replace("-", "")
        path = root / f"concept_{d8}.json"
        incoming = by_date[ymd]
        if path.is_file() and not overwrite and not merge:
            skipped.append(ymd)
            continue
        if path.is_file() and merge and not overwrite:
            try:
                with path.open(encoding="utf-8") as f:
                    old = json.load(f)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{ymd}: read_failed {e}")
                continue
            items, upserted = _merge_items(list(old.get("items") or []), incoming)
            upserted_total += upserted
            payload = dict(old)
            payload.update(
                {
                    "trade_date": str(old.get("trade_date") or ymd)[:10],
                    "items": items,
                    "n": len(items),
                    "merged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "merge_source": "em_fflow_hist",
                }
            )
            with path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            merged.append(ymd)
            continue
        items = sorted(
            incoming, key=lambda x: float(x.get("net_inflow") or 0), reverse=True
        )
        payload = {
            "trade_date": ymd,
            "items": items,
            "source": "em_fflow_hist",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n": len(items),
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        written.append(ymd)
    return written, merged, skipped, upserted_total


def backfill(
    *,
    start: str,
    end: str,
    sectors_dir: str | Path = OUT_DIR,
    max_boards: int | None = None,
    codes: list[str] | None = None,
    workers: int = 6,
    sleep_s: float = 0.05,
    overwrite: bool = False,
    merge: bool = False,
) -> dict[str, Any]:
    start8, end8 = _d8(start), _d8(end)
    start_ymd, end_ymd = _ymd(start8), _ymd(end8)
    boards = _select_boards(sectors_dir, max_boards, codes)
    hist, errors = _fetch_histories(boards, workers, sleep_s)

    by_date: dict[str, list[dict[str, Any]]] = {}
    for days in hist.values():
        for ymd, item in days.items():
            if start_ymd <= ymd <= end_ymd:
                by_date.setdefault(ymd, []).append(item)

    written, merged, skipped, upserted_total = _write_date_files(
        by_date,
        sectors_dir,
        overwrite=overwrite,
        merge=merge,
        errors=errors,
    )
    return {
        "ok": True,
        "boards": len(boards),
        "boards_ok": len(hist),
        "errors_n": len(errors),
        "errors_head": errors[:5],
        "dates_written": written,
        "dates_merged": merged,
        "dates_skipped_existing": skipped,
        "upserted_items": upserted_total,
        "range": f"{start_ymd} → {end_ymd}",
        "out_dir": str(sectors_dir),
        "merge": bool(merge),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="东财概念资金日线回补")
    ap.add_argument("--from", dest="date_from", required=True)
    ap.add_argument("--to", dest="date_to", required=True)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--max-boards", type=int, default=0, help="试跑限板数，0=全部")
    ap.add_argument(
        "--codes",
        default="",
        help="仅回补这些板块代码，逗号分隔，如 BK1785",
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sleep", type=float, default=0.05)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--merge",
        action="store_true",
        help="已有 concept_*.json 时按 code 合并写入（不整文件覆盖）",
    )
    args = ap.parse_args(argv)
    code_list = [c.strip() for c in str(args.codes or "").split(",") if c.strip()]
    meta = backfill(
        start=args.date_from,
        end=args.date_to,
        sectors_dir=args.out,
        max_boards=args.max_boards or None,
        codes=code_list or None,
        workers=args.workers,
        sleep_s=args.sleep,
        overwrite=args.overwrite,
        merge=args.merge,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0 if meta.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
