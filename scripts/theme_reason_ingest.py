"""涨停原因入库：文件 CSV → zt_reason 旁路表，可选回填天梯 theme 列。

用法：
  python scripts/theme_reason_ingest.py --date 20261117
  python scripts/theme_reason_ingest.py --csv outputs/lianban/zt_reason_20261117.csv
  python scripts/theme_reason_ingest.py --date 20261117 --patch-ladder

CSV 列：date,code,reason,theme,source（reason/theme 至少一个非空）
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.data.tdx_concept_store import TdxConceptStore  # noqa: E402


def _ymd(d8: str) -> str:
    d = str(d8).replace("-", "")[:8]
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _resolve_csv(lianban_dir: str, date8: str | None, csv_arg: str | None) -> str:
    if csv_arg:
        return csv_arg
    if not date8:
        raise SystemExit("请指定 --date 或 --csv")
    d8 = date8.replace("-", "")[:8]
    path = Path(lianban_dir) / f"zt_reason_{d8}.csv"
    if not path.is_file():
        alt = Path(lianban_dir) / "zt_reason.csv"
        if alt.is_file():
            return str(alt)
        raise SystemExit(f"找不到原因文件：{path}")
    return str(path)


def _patch_ladder(lianban_dir: str, date8: str, by_code: dict[str, dict]) -> int:
    """把 theme 写回 lianban_ladder_YYYYMMDD.csv（若存在）。"""
    d8 = date8.replace("-", "")[:8]
    path = Path(lianban_dir) / f"lianban_ladder_{d8}.csv"
    if not path.is_file():
        print(f"[skip] 无天梯文件 {path}")
        return 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    if "theme" not in fields:
        fields.append("theme")
    n = 0
    for r in rows:
        code = "".join(ch for ch in str(r.get("code") or "") if ch.isdigit())[-6:]
        info = by_code.get(code)
        if not info:
            continue
        theme = (info.get("theme") or info.get("reason") or "").strip()
        if theme and (r.get("theme") or "").strip() != theme:
            r["theme"] = theme
            n += 1
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    # 同步 latest（若指向同日或仅一份）
    latest = Path(lianban_dir) / "lianban_ladder_latest.csv"
    if latest.is_file():
        with latest.open(encoding="utf-8-sig", newline="") as f:
            lat_rows = list(csv.DictReader(f))
        if lat_rows and (lat_rows[0].get("date") or "").replace("-", "")[:8] == d8:
            import shutil

            shutil.copy2(path, latest)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="涨停原因入库 → zt_reason")
    ap.add_argument("--date", help="交易日 YYYYMMDD 或 YYYY-MM-DD")
    ap.add_argument("--csv", help="原因 CSV 路径")
    ap.add_argument(
        "--db",
        default=os.environ.get(
            "VIBE_TDX_CONCEPT_DB",
            str(_REPO / "data" / "tdx_concept.db"),
        ),
    )
    ap.add_argument(
        "--lianban-dir",
        default=os.environ.get(
            "VIBE_LIANBAN_DIR",
            str(_REPO / "outputs" / "lianban"),
        ),
    )
    ap.add_argument(
        "--patch-ladder",
        action="store_true",
        help="把 theme 回填到当日 lianban_ladder CSV",
    )
    ap.add_argument("--source", default="file", help="写入 zt_reason.source 默认值")
    args = ap.parse_args()

    csv_path = _resolve_csv(args.lianban_dir, args.date, args.csv)
    date8 = (args.date or "").replace("-", "")[:8]
    if not date8:
        # 从文件名推断
        import re

        m = re.search(r"(\d{8})", Path(csv_path).name)
        date8 = m.group(1) if m else ""

    store = TdxConceptStore(args.db)
    try:
        n = store.ingest_zt_reason_csv(csv_path, default_source=args.source)
        ymd = _ymd(date8) if date8 else ""
        total = store.count_zt_reasons(ymd) if ymd else store.count_zt_reasons()
        print(f"[ok] ingested={n} db={args.db} day_total={total} file={csv_path}")
        by_code = {r["code"]: r for r in (store.reasons_on(ymd) if ymd else [])}
    finally:
        store.close()

    if args.patch_ladder:
        if not date8:
            raise SystemExit("--patch-ladder 需要 --date 或文件名含 YYYYMMDD")
        patched = _patch_ladder(args.lianban_dir, date8, by_code)
        print(f"[ok] ladder theme patched={patched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
