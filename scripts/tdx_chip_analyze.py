#!/usr/bin/env python3
"""通达信本地日线 → 筹码峰/成本分布分析。

示例：
  python scripts/tdx_chip_analyze.py --code sz000001 \\
      --start 2025-01-01 --end 2026-11-17 --out outputs/chips
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.chips.engine import (  # noqa: E402
    CyqConfig,
    compute_cyq_series,  # noqa: E402
    ensure_turnover,
)
from quant.chips.factors import series_factor_rows  # noqa: E402
from quant.chips.report import build_chip_report  # noqa: E402
from quant.data.providers.tdx_local import (  # noqa: E402
    read_day_bars,
    resolve_vipdoc_root,
)


def _load_float_shares(tdx_root: Path, code: str) -> float | None:
    """Best-effort float shares from TDX base info if present."""
    # Common layouts vary; try gbbq / base files lightly — optional.
    # Fallback: None → CLI requires --float-shares or precomputed turnover.
    _ = (tdx_root, code)
    return None


def _estimate_float_from_amount(bars: list[dict]) -> float | None:
    """Crude proxy: median(volume / (amount/close/volume)) unused; return None."""
    _ = bars
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="TDX chip / CYQ analyzer")
    ap.add_argument("--code", required=True, help="e.g. sz000001")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--vipdoc", default=None)
    ap.add_argument("--tdx", default=r"D:\tdx", help="TDX root (for float lookup)")
    ap.add_argument(
        "--float-shares",
        type=float,
        default=None,
        help="流通股本（股）；用于 volume→turnover",
    )
    ap.add_argument("--lookback", type=int, default=120)
    ap.add_argument("--bins", type=int, default=150)
    ap.add_argument("--out", default="outputs/chips")
    ap.add_argument("--no-histogram", action="store_true")
    args = ap.parse_args()

    vipdoc = resolve_vipdoc_root(args.vipdoc or Path(args.tdx) / "vipdoc")
    bars = read_day_bars(args.code, args.start, args.end, vipdoc=vipdoc)
    if len(bars) < 40:
        print(f"FAIL: bars={len(bars)} too few", file=sys.stderr)
        return 2

    float_shares = args.float_shares
    if float_shares is None:
        float_shares = _load_float_shares(Path(args.tdx), args.code)
    if float_shares is None:
        # Approximate float from typical A-share: use amount/close as money,
        # turnover ≈ volume / float. Without float, synthesize from rolling
        # volume share of a large constant so engine can still run for demo —
        # prefer explicit --float-shares for production.
        # Use median volume * 40 as fake float (~2.5% daily turnover median).
        vols = [float(b.get("volume") or 0) for b in bars if b.get("volume")]
        if not vols:
            print("FAIL: no volume", file=sys.stderr)
            return 2
        vols_sorted = sorted(vols)
        med = vols_sorted[len(vols_sorted) // 2]
        float_shares = max(med * 40.0, 1.0)
        print(
            f"WARN: float_shares not provided; using volume-proxy {float_shares:.0f}",
            file=sys.stderr,
        )

    bars = ensure_turnover(bars, float_shares=float_shares)
    cfg = CyqConfig(bins=args.bins, lookback=args.lookback)
    report = build_chip_report(
        bars,
        code=args.code,
        config=cfg,
        histogram=not args.no_histogram,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.code.lower().replace(".", "")
    report_path = out_dir / f"chip_report_{stem}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    snaps = compute_cyq_series(bars, config=cfg)
    factor_rows = series_factor_rows(snaps)
    factors_path = out_dir / f"chip_factors_{stem}.csv"
    if factor_rows:
        with factors_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(factor_rows[0].keys()))
            writer.writeheader()
            writer.writerows(factor_rows)

    phase = report.get("phase") or {}
    metrics = report.get("metrics") or {}
    print(f"ok code={args.code} asof={report.get('asof')} -> {report_path}")
    print(
        f"  profit={metrics.get('profit_ratio')} avg_cost={metrics.get('avg_cost')} "
        f"conc90={metrics.get('concentration90')}"
    )
    print(
        f"  phase={phase.get('phase')} conf={phase.get('confidence')} "
        f"factors={factors_path}"
    )
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
