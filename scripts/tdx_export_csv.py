#!/usr/bin/env python3
"""批量将通达信 vipdoc 日线导出为系统可用 CSV。

按 ``.day`` 文件路径直接解析（保留 sh/sz/bj 前缀，避免指数/债被误判到错误市场）。

示例：
  python scripts/tdx_export_csv.py --vipdoc D:\\tdx\\vipdoc --start 2026-10-17 \\
      --end 2026-11-17 --out data/tdx_csv_1m --quiet
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.data.providers.tdx_local import resolve_vipdoc_root  # noqa: E402


def _yyyymmdd_to_iso(value: int) -> str:
    raw = f"{int(value):08d}"
    return f"{raw[0:4]}-{raw[4:6]}-{raw[6:8]}"


def _read_day_file(path: Path, start: str, end: str) -> list[dict]:
    """Parse a TDX .day file and filter ``[start, end]`` (ISO dates)."""
    size = path.stat().st_size
    if size < 32:
        return []
    start_s, end_s = str(start)[:10], str(end)[:10]
    out: list[dict] = []
    with path.open("rb") as fh:
        for _ in range(size // 32):
            raw = fh.read(32)
            if len(raw) < 32:
                break
            d, o, h, low, c, amt, vol, _res = struct.unpack("<IIIIIfII", raw)
            if d < 19900101:
                continue
            date = _yyyymmdd_to_iso(d)
            if date < start_s or date > end_s:
                continue
            out.append(
                {
                    "date": date,
                    "open": o / 100.0,
                    "high": h / 100.0,
                    "low": low / 100.0,
                    "close": c / 100.0,
                    "volume": float(vol),
                    "amount": float(amt),
                }
            )
    return out


def _discover_day_files(vipdoc: Path, markets: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for market in markets:
        lday = vipdoc / market / "lday"
        if not lday.is_dir():
            continue
        files.extend(sorted(lday.glob("*.day")))
    return files


def _resolve_day_path(vipdoc: Path, code: str) -> Path | None:
    text = code.strip().lower()
    if text[:2] in ("sh", "sz", "bj") and len(text) >= 8:
        path = vipdoc / text[:2] / "lday" / f"{text}.day"
        return path if path.is_file() else None
    digits = "".join(ch for ch in text if ch.isdigit())
    for market in ("sh", "sz", "bj"):
        path = vipdoc / market / "lday" / f"{market}{digits}.day"
        if path.is_file():
            return path
    return None


def _write_csv(path: Path, bars: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["date", "open", "high", "low", "close", "volume", "amount"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for bar in bars:
            writer.writerow({k: bar.get(k, "") for k in fields})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出通达信 .day → CSV")
    parser.add_argument("--vipdoc", default=None, help="vipdoc 目录")
    parser.add_argument("--out", default="data/tdx_csv", help="输出目录")
    parser.add_argument(
        "--codes",
        default="",
        help="逗号分隔代码（空=扫描 vipdoc 全市场）",
    )
    parser.add_argument("--start", default="1990-01-01")
    parser.add_argument("--end", default="2099-12-31")
    parser.add_argument(
        "--markets",
        default="sh,sz,bj",
        help="全市场扫描时的市场子目录",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多导出 N 只（0=不限制）",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="少打印：每 500 只汇报一次进度",
    )
    args = parser.parse_args(argv)

    vipdoc = resolve_vipdoc_root(args.vipdoc)
    if not vipdoc.is_dir():
        print(f"FAIL: vipdoc 不存在 {vipdoc}", file=sys.stderr)
        return 2

    markets = tuple(m.strip() for m in args.markets.split(",") if m.strip())
    if args.codes.strip():
        day_files: list[Path] = []
        for code in (c.strip() for c in args.codes.split(",") if c.strip()):
            path = _resolve_day_path(vipdoc, code)
            if path is None:
                print(f"ERR {code}: day 文件不存在", file=sys.stderr)
            else:
                day_files.append(path)
    else:
        day_files = _discover_day_files(vipdoc, markets)
        print(f"discovered {len(day_files)} day files under {vipdoc}")

    if args.limit > 0:
        day_files = day_files[: args.limit]

    out_root = Path(args.out)
    ok = 0
    empty = 0
    errors = 0
    total = len(day_files)
    for i, day_path in enumerate(day_files, 1):
        code = day_path.stem.lower()
        try:
            bars = _read_day_file(day_path, args.start, args.end)
        except Exception as exc:
            print(f"ERR {code}: {exc}", file=sys.stderr)
            errors += 1
            continue
        if not bars:
            empty += 1
            if args.quiet and (i % 500 == 0 or i == total):
                print(f"… {i}/{total} ok={ok} empty={empty} errors={errors}")
            continue
        market = code[:2] if code[:2] in ("sh", "sz", "bj") else "ot"
        path = out_root / market / f"{code}.csv"
        _write_csv(path, bars)
        ok += 1
        if args.quiet:
            if i % 500 == 0 or i == total:
                print(f"… {i}/{total} ok={ok} empty={empty} errors={errors}")
        else:
            print(f"OK {code} -> {path} ({len(bars)} bars)")

    print(f"done ok={ok} empty={empty} errors={errors} out={out_root}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
