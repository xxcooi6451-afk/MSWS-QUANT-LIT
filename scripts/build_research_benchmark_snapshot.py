"""Build the fixed Task 8C multi-asset snapshot from local TDX daily bars."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.data.providers.tdx_local import (  # noqa: E402
    read_day_bars_struct,
    resolve_vipdoc_root,
)
from quant.data.snapshot import SnapshotManager  # noqa: E402

DEFAULT_CODES = (
    "sh600519",
    "sz000001",
    "sz300750",
    "sh601318",
    "sh600036",
    "sz000858",
    "sh601899",
    "sz002594",
    "sh600030",
    "sz002415",
    "sh603259",
    "sz300059",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vipdoc")
    parser.add_argument(
        "--snapshot-root", type=Path, default=ROOT / "data" / "snapshots",
    )
    parser.add_argument("--snapshot-id", default="TDX-RESEARCH-BENCH-2024H1-V1")
    parser.add_argument("--start", default="2024-01-02")
    parser.add_argument("--end", default="2024-06-28")
    parser.add_argument("--codes", default=",".join(DEFAULT_CODES))
    return parser


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    codes = tuple(
        code.strip().lower() for code in args.codes.split(",") if code.strip()
    )
    if len(codes) < 3 or len(set(codes)) != len(codes):
        raise ValueError("at least three unique stock codes are required")
    vipdoc = resolve_vipdoc_root(args.vipdoc).resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    source_dir = (temp_root / f"research-benchmark-{uuid.uuid4().hex}").resolve()
    if source_dir.parent != temp_root:
        raise ValueError("unsafe snapshot staging path")
    source_dir.mkdir()
    rows: list[dict[str, object]] = []
    source_records = []
    try:
        expected_dates: set[str] | None = None
        for code in codes:
            day_path = vipdoc / code[:2] / "lday" / f"{code}.day"
            bars = read_day_bars_struct(code, args.start, args.end, vipdoc=vipdoc)
            if not bars:
                raise ValueError(f"no local TDX daily bars for {code}")
            dates = {str(bar["date"]) for bar in bars}
            if expected_dates is None:
                expected_dates = dates
            elif dates != expected_dates:
                raise ValueError(f"incomplete common trading calendar for {code}")
            for bar in bars:
                volume = float(bar["volume"])
                amount = float(bar["amount"])
                prices = [float(bar[key]) for key in ("open", "high", "low", "close")]
                if volume <= 0.0 or amount <= 0.0 or not all(
                    math.isfinite(value) and value > 0.0 for value in prices
                ):
                    raise ValueError(
                        f"invalid local TDX bar for {code} on {bar['date']}"
                    )
                vwap = amount / volume
                if not min(prices) - 0.02 <= vwap <= max(prices) + 0.02:
                    raise ValueError(f"amount/volume is not a valid VWAP for {code}")
                rows.append({
                    "date": bar["date"],
                    "code": code,
                    "open": bar["open"],
                    "high": bar["high"],
                    "low": bar["low"],
                    "close": bar["close"],
                    "volume": volume,
                    "vwap": vwap,
                })
            source_records.append({
                "code": code,
                "path": day_path.relative_to(vipdoc).as_posix(),
                "sha256": hashlib.sha256(day_path.read_bytes()).hexdigest(),
                "records": len(bars),
            })

        rows.sort(key=lambda row: (str(row["date"]), str(row["code"])))
        fields = ["date", "code", "open", "high", "low", "close", "volume", "vwap"]
        _write_csv(source_dir / "market" / "daily.csv", fields, rows)
        _write_csv(
            source_dir / "meta" / "security.csv",
            ["code", "name", "listing_date", "delisting_date", "exchange"],
            [{
                "code": code,
                "name": "",
                "listing_date": "",
                "delisting_date": "",
                "exchange": code[:2].upper(),
            } for code in codes],
        )
        (source_dir / "meta" / "source_manifest.json").write_text(
            json.dumps({
                "schema_version": "tdx_research_benchmark_source_v1",
                "start": args.start,
                "end": args.end,
                "price_adjustment": "none",
                "vwap": "amount / volume",
                "turnover": "not_available_not_imputed",
                "sources": source_records,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manager = SnapshotManager(root=args.snapshot_root)
        snapshot = manager.create(
            snapshot_id=args.snapshot_id,
            source_dir=source_dir,
            dataset_name="TDX local A-share daily research benchmark",
            dataset_version="2024H1-v1",
            source="tdx_vipdoc_unadjusted",
            effective_start=args.start,
            effective_end=args.end,
            record_count=len(rows),
        )
        manager.verify(snapshot.snapshot_id)
        print(json.dumps({
            "snapshot_id": snapshot.snapshot_id,
            "path": str(manager.path(snapshot.snapshot_id)),
            "checksum": snapshot.checksum,
            "assets": len(codes),
            "dates": len(expected_dates or ()),
            "records": len(rows),
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        if source_dir.parent == temp_root and source_dir.exists():
            shutil.rmtree(source_dir)


if __name__ == "__main__":
    raise SystemExit(main())
