"""Multi-period rolling MV rebalancing with transaction costs (plan 6.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.rolling_optimizer import (
    RollingOptimizeConfig,
    rolling_optimize,
)

SYMBOLS = ("A", "B", "C", "D")


def _returns(n: int = 240, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.array([0.0012, 0.0008, 0.0004, 0.0001])
    noise = rng.normal(0, 0.01, size=(n, len(SYMBOLS)))
    data = noise + drift
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(data, index=index, columns=list(SYMBOLS))


def _config(**overrides) -> RollingOptimizeConfig:
    base = {"lookback": 60, "rebalance_every": 20, "max_weight": 0.5}
    base.update(overrides)
    return RollingOptimizeConfig(**base)


def test_weight_path_rows_sum_to_one_and_respect_caps():
    result = rolling_optimize(_returns(), config=_config())
    assert result.n_rebalances == 9  # positions 60, 80, ..., 220
    assert set(result.weight_path.columns) == set(SYMBOLS)
    row_sums = result.weight_path.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6)
    assert (result.weight_path.values <= 0.5 + 1e-6).all()
    assert (result.weight_path.values >= -1e-9).all()


def test_rebalance_schedule_matches_config():
    result = rolling_optimize(_returns(), config=_config(rebalance_every=30))
    expected = [60, 90, 120, 150, 180, 210]
    assert list(result.weight_path.index) == list(_returns().index[expected])


def test_explicit_rebalance_dates_are_honoured():
    panel = _returns()
    dates = [panel.index[80], panel.index[140]]
    result = rolling_optimize(panel, config=_config(), rebalance_dates=dates)
    assert list(result.weight_path.index) == dates


def test_no_lookahead_future_data_does_not_change_past_weights():
    panel = _returns()
    baseline = rolling_optimize(panel, config=_config())

    perturbed = panel.copy()
    perturbed.iloc[120:] = perturbed.iloc[120:] * 3.0
    after = rolling_optimize(perturbed, config=_config())

    # Rebalances at rows 60 / 80 / 100 only use data before row 120.
    common = baseline.weight_path.index[:3]
    assert list(after.weight_path.index[:3]) == list(common)
    pd.testing.assert_frame_equal(
        baseline.weight_path.loc[common], after.weight_path.loc[common]
    )


def test_transaction_cost_totals_and_rate():
    cfg = _config(transaction_cost_bps=25.0)
    result = rolling_optimize(_returns(), config=cfg)
    expected = result.total_turnover * 25.0 / 10_000.0
    assert result.total_cost == pytest.approx(expected, rel=1e-9)
    assert result.transaction_cost.sum() == pytest.approx(result.total_cost, rel=1e-9)
    assert result.total_turnover == pytest.approx(result.turnover.sum(), rel=1e-9)


def test_higher_cost_does_not_increase_turnover():
    cheap = rolling_optimize(_returns(), config=_config(transaction_cost_bps=0.0))
    costly = rolling_optimize(_returns(), config=_config(transaction_cost_bps=500.0))
    assert costly.total_turnover <= cheap.total_turnover + 1e-9


def test_turnover_limit_is_respected_per_rebalance():
    start = dict.fromkeys(SYMBOLS, 0.25)
    result = rolling_optimize(
        _returns(),
        config=_config(turnover_limit=0.5, transaction_cost_bps=0.0),
        initial_weights=start,
    )
    assert (result.turnover.values <= 0.5 + 1e-6).all()
    assert all(r.constraint_report["turnover_limit"] for r in result.results)


def test_cash_start_flags_infeasible_turnover_limit():
    # Reaching a fully-invested book from cash needs L1 turnover of 1, so a 0.5
    # limit is infeasible on the first rebalance; the optimizer must say so
    # rather than silently violate it.
    result = rolling_optimize(
        _returns(), config=_config(turnover_limit=0.5, transaction_cost_bps=0.0)
    )
    assert result.statuses[0] == "fallback"
    assert result.results[0].constraint_report["turnover_limit"] is False
    # Later rebalances start from a feasible book and satisfy the limit.
    assert all(r.constraint_report["turnover_limit"] for r in result.results[1:])


def test_initial_weights_feed_first_turnover():
    start = dict.fromkeys(SYMBOLS, 0.25)
    result = rolling_optimize(
        _returns(), config=_config(transaction_cost_bps=0.0), initial_weights=start
    )
    cash_start = rolling_optimize(_returns(), config=_config(transaction_cost_bps=0.0))
    # Starting fully invested trades less than starting from cash.
    assert result.turnover.iloc[0] <= cash_start.turnover.iloc[0] + 1e-9


def test_empty_and_short_inputs_raise():
    with pytest.raises(ValueError):
        rolling_optimize(pd.DataFrame(), config=_config())
    with pytest.raises(ValueError):
        rolling_optimize(_returns(), config=_config(lookback=1))
    with pytest.raises(ValueError):
        # Only 10 rows but a 60-row lookback -> no rebalance is possible.
        rolling_optimize(_returns(n=10), config=_config())


def test_to_dict_serialises_path_and_costs():
    result = rolling_optimize(_returns(), config=_config())
    payload = result.to_dict()
    assert payload["n_rebalances"] == result.n_rebalances
    assert len(payload["weight_path"]) == result.n_rebalances
    assert set(next(iter(payload["weight_path"].values()))) == set(SYMBOLS)
    assert payload["total_cost"] == pytest.approx(round(result.total_cost, 6), rel=1e-6)


def test_window_with_too_few_observations_is_skipped():
    """A window that shrinks below min_observations after dropna is skipped."""
    panel = _returns()
    dense = rolling_optimize(panel, config=_config())

    sparse = panel.copy()
    sparse.iloc[20:80] = np.nan  # every window ending in 20..80 becomes tiny
    result = rolling_optimize(sparse, config=_config())

    assert result.n_rebalances < dense.n_rebalances
    assert result.n_rebalances > 0
    assert list(result.weight_path.index) == sorted(result.weight_path.index)
