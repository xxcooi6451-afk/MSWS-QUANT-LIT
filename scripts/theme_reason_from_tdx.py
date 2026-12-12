"""用 TDX 概念库为连板天梯回填涨停「交易题材」原因（本地、零外网）。

策略：对每只涨停股取成员数最小的若干 GN（过滤噪声/过宽），
拼成 theme/reason，写入 zt_reason 旁路表，并可回填天梯 CSV theme 列。

用法：
  python scripts/theme_reason_from_tdx.py --date 20261113
  python scripts/theme_reason_from_tdx.py --date 20261113 --patch-ladder --top 2
  python scripts/theme_reason_from_tdx.py --all-recent 10
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.data.tdx_concept_store import TdxConceptStore  # noqa: E402

_NOISE = (
    "含B股",
    "含H股",
    "昨日",
    "今日",
    "涨停",
    "跌停",
    "融资融券",
    "沪股通",
    "深股通",
    "标普道琼斯",
    "富时罗素",
    "MSCI",
    "微盘股",
    "破净",
    "低市净",
    "高股息",
    "次新股",
    "ST股",
    "股权转让",
    "证金持股",
)


def _ymd(d8: str) -> str:
    d = str(d8).replace("-", "")[:8]
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _list_ladder_dates(lianban_dir: str, limit: int = 30) -> list[str]:
    out = []
    for path in Path(lianban_dir).iterdir():
        name = path.name
        if not name.startswith("lianban_ladder_"):
            continue
        if "latest" in name or "range" in name or "daily" in name:
            continue
        m = re.search(r"(\d{8})", name)
        if m:
            out.append(m.group(1))
    return sorted(set(out))[-limit:]


def _pick_themes(
    store: TdxConceptStore,
    code: str,
    *,
    top: int,
    max_members: int,
    residual: bool = False,
) -> list[str]:
    """选取最窄 GN 题材名。

    residual=True 时对仍空的个股放宽：提高成员上限 → 去掉噪声过滤 →
    取任意 GN（保证尽量全量回填）。
    """
    concepts = store.concepts_of(code, kinds=["GN"])

    def _collect(*, cap: int, drop_noise: bool) -> list[str]:
        kept = []
        for c in concepts:
            name = str(c.get("name") or "").strip()
            mc = int(c.get("member_count") or 0)
            if not name or mc <= 0:
                continue
            if cap > 0 and mc > cap:
                continue
            if drop_noise and any(h in name for h in _NOISE):
                continue
            kept.append((mc, name))
        kept.sort(key=lambda x: (x[0], x[1]))
        seen: set[str] = set()
        names: list[str] = []
        for _, n in kept:
            if n in seen:
                continue
            seen.add(n)
            names.append(n)
            if len(names) >= top:
                break
        return names

    names = _collect(cap=max_members, drop_noise=True)
    if names or not residual:
        return names
    # 宽概念兜底（如「芯片」成员数 >400）
    names = _collect(cap=max(max_members, 2500), drop_noise=True)
    if names:
        return names
    names = _collect(cap=0, drop_noise=True)  # cap=0 → 不限
    if names:
        return names
    return _collect(cap=0, drop_noise=False)


def _build_reason_rows(
    rows,
    *,
    store: TdxConceptStore,
    ymd: str,
    top: int,
    max_members: int,
    patch_ladder: bool,
    source: str,
):
    reason_rows = []
    patched = 0
    miss_codes: list[str] = []
    for row in rows:
        code = "".join(ch for ch in str(row.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        labels = _pick_themes(
            store, code, top=top, max_members=max_members, residual=False
        )
        if not labels:
            labels = _pick_themes(
                store, code, top=top, max_members=max_members, residual=True
            )
        if not labels:
            miss_codes.append(code)
            continue
        theme = "+".join(labels)
        reason_rows.append(
            {
                "date": ymd,
                "code": code,
                "reason": theme,
                "theme": labels[0],
                "source": source,
            }
        )
        if patch_ladder and (row.get("theme") or "").strip() != theme:
            row["theme"] = theme
            patched += 1
    return reason_rows, patched, miss_codes


def _write_patched_ladder(path: Path, rows, fields, d8: str) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    latest = path.parent / "lianban_ladder_latest.csv"
    if latest.is_file():
        with latest.open(encoding="utf-8-sig", newline="") as f:
            latest_rows = list(csv.DictReader(f))
        if latest_rows and (latest_rows[0].get("date") or "").replace("-", "")[:8] == d8:
            import shutil

            shutil.copy2(path, latest)


def backfill_date(
    *,
    store: TdxConceptStore,
    lianban_dir: str,
    date8: str,
    top: int,
    max_members: int,
    patch_ladder: bool,
    source: str,
) -> dict:
    d8 = date8.replace("-", "")[:8]
    ymd = _ymd(d8)
    path = Path(lianban_dir) / f"lianban_ladder_{d8}.csv"
    if not path.is_file():
        return {"date": ymd, "ok": False, "error": f"missing {path}"}

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    if "theme" not in fields:
        fields.append("theme")

    reason_rows, patched, miss_codes = _build_reason_rows(
        rows,
        store=store,
        ymd=ymd,
        top=top,
        max_members=max_members,
        patch_ladder=patch_ladder,
        source=source,
    )

    n = store.ingest_zt_reason_rows(reason_rows, default_source=source)

    # 旁路 CSV 便于 file 源与人工校对
    out_path = Path(lianban_dir) / f"zt_reason_{d8}.csv"
    out_csv = str(out_path)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "code", "reason", "theme", "source"])
        w.writeheader()
        w.writerows(reason_rows)

    if patch_ladder and rows:
        _write_patched_ladder(path, rows, fields, d8)

    return {
        "date": ymd,
        "ok": True,
        "ladder_rows": len(rows),
        "reason_rows": n,
        "csv": out_csv,
        "ladder_patched": patched if patch_ladder else 0,
        "miss_codes": miss_codes,
        "miss_n": len(miss_codes),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TDX 窄概念回填涨停原因")
    ap.add_argument("--date", help="YYYYMMDD / YYYY-MM-DD")
    ap.add_argument("--all-recent", type=int, default=0, help="最近 N 个有天梯交易日")
    ap.add_argument("--top", type=int, default=2, help="每股取几个最窄 GN")
    ap.add_argument("--max-members", type=int, default=400, help="GN 成员数上限")
    ap.add_argument("--patch-ladder", action="store_true")
    ap.add_argument("--source", default="tdx_gn")
    ap.add_argument(
        "--db",
        default=os.environ.get(
            "VIBE_TDX_CONCEPT_DB", str(_REPO / "data" / "tdx_concept.db")
        ),
    )
    ap.add_argument(
        "--lianban-dir",
        default=os.environ.get(
            "VIBE_LIANBAN_DIR", str(_REPO / "outputs" / "lianban")
        ),
    )
    args = ap.parse_args()

    dates: list[str] = []
    if args.date:
        dates = [args.date.replace("-", "")[:8]]
    elif args.all_recent:
        dates = _list_ladder_dates(args.lianban_dir, limit=args.all_recent)
    else:
        raise SystemExit("请指定 --date 或 --all-recent N")

    if not Path(args.db).is_file():
        raise SystemExit(f"概念库不存在: {args.db}")

    store = TdxConceptStore(args.db)
    try:
        for d8 in dates:
            info = backfill_date(
                store=store,
                lianban_dir=args.lianban_dir,
                date8=d8,
                top=max(1, args.top),
                max_members=max(50, args.max_members),
                patch_ladder=args.patch_ladder,
                source=args.source,
            )
            print(info)
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
