"""End-to-end integration: fundamental data -> factor panel -> selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.strategies.selection import create_multi_factor_strategy
from quant.data.fundamental import (
    FundamentalRecord,
    FundamentalStore,
    build_factor_panel,
)


def _price_panel(n_days: int = 250, n_symbols: int = 6, seed: int = 5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n_days, freq="B")
    syms = [f"S{i:02d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0),
        index=idx, columns=syms,
    ).abs() + 10
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.005, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.005, close.shape))),
        "volume": pd.DataFrame(
            rng.integers(1_000_000, 10_000_000, close.shape), index=idx, columns=syms
        ),
    }
    panel["amount"] = panel["close"] * panel["volume"]
    return syms, panel, close


def _store(syms: list[str]) -> FundamentalStore:
    recs: list[FundamentalRecord] = []
    periods = ["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"]
    for q, period in enumerate(periods):
        ann = (pd.Timestamp(period) + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        for i, s in enumerate(syms):
            recs.append(FundamentalRecord(s, period, ann, {
                "earnings_ps": 1.0 + q * 0.3 + i * 0.1,
                "book_ps": 10.0 + q + i,
                "sales_ps": 8.0 + q + i,
                "roe": 0.10 + q * 0.02,
                "roa": 0.05 + q * 0.01,
            }))
    return FundamentalStore(recs)


def test_value_quality_selection_end_to_end() -> None:
    syms, panel, close = _price_panel()
    store = _store(syms)
    merged = build_factor_panel(
        panel, store, fields=["earnings_ps", "book_ps", "sales_ps", "roe", "roa"]
    )
    for f in ["earnings_ps", "book_ps", "sales_ps", "roe", "roa"]:
        assert f in merged

    strat = create_multi_factor_strategy(
        factor_ids=["ep", "bp", "roe", "roa"],
        weight_method="equal",
        top_n=3,
        max_weight=0.4,
        rebalance_freq="M",
    )
    targets = strat.generate_targets(syms, merged, close)
    assert strat.diagnostics.n_rebalances >= 6
    for sid in syms:
        assert len(targets[sid]) == len(close.index)


def test_fundamental_pit_boundary_in_selection() -> None:
    """Selections before the first announcement must be flat (no fundamentals)."""
    syms, panel, close = _price_panel(n_days=120)
    store = _store(syms)
    merged = build_factor_panel(panel, store, fields=["earnings_ps", "book_ps", "roe"])
    strat = create_multi_factor_strategy(
        factor_ids=["ep", "bp", "roe"], top_n=3, max_weight=0.4, rebalance_freq="M"
    )
    targets = strat.generate_targets(syms, merged, close)
    # First rebalance ~2023-01-02: no fundamentals announced yet => no positions.
    first_bar_qty = sum(targets[s][0] for s in syms)
    assert first_bar_qty == 0
