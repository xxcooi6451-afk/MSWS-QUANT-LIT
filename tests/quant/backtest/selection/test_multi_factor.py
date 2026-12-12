"""Tests for the multi-factor cross-sectional selection strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.strategies.selection import (
    MultiFactorConfig,
    MultiFactorSelectionStrategy,
    create_multi_factor_strategy,
)
from quant.exceptions import ConfigurationError
from quant.selection import TradabilityRules


def _panel(n_days: int = 260, n_symbols: int = 10, seed: int = 3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    base = 100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0)
    close = pd.DataFrame(base, index=dates, columns=symbols).abs() + 10
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.005, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.005, close.shape))),
        "volume": pd.DataFrame(
            rng.integers(1_000_000, 10_000_000, close.shape),
            index=dates,
            columns=symbols,
        ),
    }
    panel["amount"] = panel["close"] * panel["volume"]
    panel["market_ret"] = pd.DataFrame(
        rng.normal(0, 0.01, (n_days, 1)), index=dates, columns=["MKT"]
    )
    panel["float_shares"] = pd.DataFrame(
        np.repeat(rng.uniform(1e8, 1e9, (1, n_symbols)), n_days, axis=0),
        index=dates,
        columns=symbols,
    )
    panel["mktcap"] = panel["close"] * panel["float_shares"]
    return symbols, panel, close


def test_generate_targets_alignment() -> None:
    symbols, panel, close = _panel()
    strat = create_multi_factor_strategy(
        factor_ids=["mom_20", "mom_60", "vol_20"],
        top_n=4,
        max_weight=0.3,
        rebalance_freq="M",
    )
    targets = strat.generate_targets(symbols, panel, close)
    assert set(targets) == set(symbols)
    for sid in symbols:
        assert len(targets[sid]) == len(close.index)
        assert all(q >= 0 for q in targets[sid])
        assert all(q % 100 == 0 for q in targets[sid])


def test_monthly_rebalances_hold_between_periods() -> None:
    symbols, panel, close = _panel()
    strat = create_multi_factor_strategy(
        factor_ids=["mom_20"],
        top_n=3,
        max_weight=0.4,
        rebalance_freq="M",
    )
    targets = strat.generate_targets(symbols, panel, close)
    # Within a calendar month quantities must be constant (held).
    for sid in symbols:
        s = pd.Series(targets[sid], index=close.index)
        nunique_per_month = s.groupby(s.index.to_period("M")).nunique()
        assert (nunique_per_month <= 1).all()


def test_walk_forward_no_lookahead() -> None:
    """Targets must not change when future data is appended (PIT safety)."""
    symbols, panel, close = _panel(n_days=200)
    strat = create_multi_factor_strategy(
        factor_ids=["mom_20", "rev_5"], top_n=3, max_weight=0.4, rebalance_freq="M"
    )
    full = strat.generate_targets(symbols, panel, close)

    # Truncate everything to the first 150 bars and regenerate.
    cut = close.index[149]
    panel_trunc = {k: v[v.index <= cut] for k, v in panel.items()}
    close_trunc = close[close.index <= cut]
    strat2 = create_multi_factor_strategy(
        factor_ids=["mom_20", "rev_5"], top_n=3, max_weight=0.4, rebalance_freq="M"
    )
    trunc = strat2.generate_targets(symbols, panel_trunc, close_trunc)

    for sid in symbols:
        assert trunc[sid] == full[sid][: len(close_trunc)], (
            f"look-ahead detected for {sid}"
        )


def test_missing_price_raises() -> None:
    symbols, panel, close = _panel()
    strat = create_multi_factor_strategy(factor_ids=["mom_20"], top_n=3, rebalance_freq="M")
    bad_prices = close.copy()
    # Symbol S09 has no price column -> sizing should fail.
    bad_prices = bad_prices.drop(columns=["S09"])
    with pytest.raises(ConfigurationError):
        strat.generate_targets(symbols, panel, bad_prices)


def test_empty_universe_raises() -> None:
    _, panel, close = _panel()
    strat = create_multi_factor_strategy(factor_ids=["mom_20"])
    with pytest.raises(ConfigurationError):
        strat.generate_targets([], panel, close)


def test_build_strategy_config_shape() -> None:
    symbols, panel, close = _panel()
    strat = create_multi_factor_strategy(
        factor_ids=["mom_20", "vol_20"], top_n=3, max_weight=0.4, rebalance_freq="M"
    )
    cfg = strat.build_strategy_config(symbols, panel, close, max_position_pct=0.5)
    assert set(cfg.keys()) >= {"targets", "cash"}
    assert cfg["max_position_pct"] == 0.5
    assert isinstance(cfg["targets"], dict)


def test_diagnostics_populated() -> None:
    symbols, panel, close = _panel()
    strat = create_multi_factor_strategy(
        factor_ids=["mom_20", "rev_5"], top_n=4, max_weight=0.3, rebalance_freq="M"
    )
    strat.generate_targets(symbols, panel, close)
    assert strat.diagnostics.n_rebalances >= 6
    assert strat.diagnostics.avg_positions > 0
    assert strat.diagnostics.avg_turnover >= 0


def test_tradability_filter_drops_limit_up_name() -> None:
    """A name closing at limit-up must not be bought on the decision bar."""
    symbols, panel, close = _panel(n_days=140, n_symbols=5)
    bar = 100
    sym = symbols[0]
    col = close.columns.get_loc(sym)
    close.iloc[bar, col] = close.iloc[bar - 1, col] * 1.10  # limit-up (+10%)

    base = MultiFactorSelectionStrategy(MultiFactorConfig(
        factor_ids=["mom_20"], top_n=len(symbols), max_weight=0.2,
        rebalance_freq="D",
    ))
    base_targets = base.generate_targets(symbols, panel, close)
    assert base_targets[sym][bar] > 0  # unfiltered: still selected

    filtered = MultiFactorSelectionStrategy(MultiFactorConfig(
        factor_ids=["mom_20"], top_n=len(symbols), max_weight=0.2,
        rebalance_freq="D", tradability=TradabilityRules(),
    ))
    filtered_targets = filtered.generate_targets(symbols, panel, close)
    assert filtered_targets[sym][bar] == 0
