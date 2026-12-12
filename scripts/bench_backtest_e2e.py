"""Reproducible M4 benchmark for the multi-asset backtest core.

The core path covers target-position generation, PortfolioEngine execution,
and PerformanceEngine metrics. ``core_seconds`` excludes synthetic market
construction; ``total_seconds`` includes it. No network, database, or HTML
report is used.

Usage:
    python scripts/bench_backtest_e2e.py
    python scripts/bench_backtest_e2e.py --assets 20 --days 100
    python scripts/bench_backtest_e2e.py --json docs/audit/backtest_e2e.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.backtest.performance import PerformanceEngine  # noqa: E402
from quant.context import BacktestContext  # noqa: E402
from quant.lineage import RunLineage  # noqa: E402
from quant.policies import (  # noqa: E402
    CostPolicy,
    ExecutionPolicy,
    PriceLimitPolicy,
)
from quant.portfolio.engine import PortfolioEngine  # noqa: E402
from scripts.bench_mining_e2e import RssSampler  # noqa: E402


def make_market(
    assets: int, days: int, seed: int = 42
) -> tuple[dict, np.ndarray, list[str]]:
    """Build an aligned OHLCV market and its close matrix."""
    if assets < 1 or days < 2:
        raise ValueError("assets must be >= 1 and days must be >= 2")
    rng = np.random.default_rng(seed)
    codes = [f"S{i:04d}" for i in range(assets)]
    dates = pd.bdate_range("2021-01-04", periods=days).strftime("%Y-%m-%d").tolist()
    returns = rng.normal(0.0002, 0.012, (days, assets))
    close = 20.0 * np.exp(np.cumsum(returns, axis=0))
    open_ = np.vstack((close[0], close[:-1])) * rng.normal(
        1.0, 0.0015, (days, assets)
    )
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    volume = rng.integers(500_000, 5_000_000, (days, assets))
    bars = {
        code: [
            {
                "date": dates[i],
                "open": float(open_[i, j]),
                "high": float(high[i, j]),
                "low": float(low[i, j]),
                "close": float(close[i, j]),
                "volume": float(volume[i, j]),
            }
            for i in range(days)
        ]
        for j, code in enumerate(codes)
    }
    return bars, close, codes


def make_targets(close: np.ndarray, codes: list[str], cash: float,
                 lookback: int, rebalance: int) -> dict[str, list[int]]:
    """Generate causal equal-weight momentum targets in board lots."""
    days, assets = close.shape
    if not 1 <= lookback < days:
        raise ValueError("lookback must be in [1, days)")
    if rebalance < 1:
        raise ValueError("rebalance must be >= 1")
    matrix = np.zeros((days, assets), dtype=np.int64)
    current = np.zeros(assets, dtype=np.int64)
    top_n = max(1, assets // 5)
    for i in range(days):
        if i >= lookback and (i - lookback) % rebalance == 0:
            score = close[i] / close[i - lookback] - 1.0
            selected = np.argpartition(score, -top_n)[-top_n:]
            current.fill(0)
            allocation = cash / top_n
            lots = np.floor(allocation / close[i, selected] / 100.0)
            current[selected] = lots.astype(np.int64) * 100
        matrix[i] = current
    return {code: matrix[:, j].tolist() for j, code in enumerate(codes)}


def _context(bars: dict, seed: int) -> BacktestContext:
    dates = next(iter(bars.values()))
    return BacktestContext(
        run_id="bench-backtest-e2e",
        strategy_id="cross-sectional-momentum",
        strategy_version="1",
        snapshot_id="synthetic",
        universe_id="synthetic",
        universe_version="1",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date=dates[0]["date"],
        end_date=dates[-1]["date"],
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=3),
        cost_policy=CostPolicy(
            fee_rate=0.0003,
            slippage_rate=0.0005,
            enforce_t1=True,
            max_order_value_pct=1.0,
        ),
        random_seed=seed,
        simulation_time=dates[0]["date"] + "T15:00:00",
        data={"bars": bars},
        lineage=RunLineage(
            run_id="bench-backtest-e2e",
            created_at=dates[0]["date"] + "T00:00:00",
        ),
        price_limit_policy=PriceLimitPolicy(enabled=True),
    )


def run_benchmark(*, assets: int = 1000, days: int = 1260, seed: int = 42,
                  lookback: int = 20, rebalance: int = 20) -> dict:
    """Run the M4 core path and return JSON-serialisable measurements."""
    started = time.perf_counter()
    bars, close, codes = make_market(assets, days, seed)
    setup_seconds = time.perf_counter() - started
    cash = float(assets * 100_000)
    with RssSampler() as sampler:
        started = time.perf_counter()
        targets = make_targets(close, codes, cash, lookback, rebalance)
        target_seconds = time.perf_counter() - started

        started = time.perf_counter()
        result = PortfolioEngine().run(
            context=_context(bars, seed),
            strategy_config={
                "targets": targets,
                "cash": cash,
                "max_position_pct": 1.0,
            },
        )
        engine_seconds = time.perf_counter() - started

        started = time.perf_counter()
        metrics = PerformanceEngine.compute(list(result.nav))
        metrics_seconds = time.perf_counter() - started

    core_seconds = target_seconds + engine_seconds + metrics_seconds
    total_seconds = setup_seconds + core_seconds
    if len(result.nav) != days or metrics.days != days:
        raise RuntimeError("benchmark produced an incomplete NAV series")
    if not np.isfinite(metrics.final_value) or metrics.final_value <= 0:
        raise RuntimeError("benchmark produced an invalid final portfolio value")
    return {
        "assets": assets,
        "days": days,
        "bars": assets * days,
        "lookback": lookback,
        "rebalance": rebalance,
        "seed": seed,
        "setup_seconds_excluded": round(setup_seconds, 4),
        "target_seconds": round(target_seconds, 4),
        "engine_seconds": round(engine_seconds, 4),
        "metrics_seconds": round(metrics_seconds, 4),
        "core_seconds": round(core_seconds, 4),
        "total_seconds": round(total_seconds, 4),
        "within_10_minutes": total_seconds <= 600.0,
        "peak_rss_mb": round(sampler.peak_mb, 1),
        "trades": len(result.trades),
        "cancelled": len(result.cancelled),
        "final_value": metrics.final_value,
        "total_return_pct": metrics.total_return,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=int, default=1000)
    parser.add_argument("--days", type=int, default=1260)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--rebalance", type=int, default=20)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    result = run_benchmark(
        assets=args.assets,
        days=args.days,
        seed=args.seed,
        lookback=args.lookback,
        rebalance=args.rebalance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
