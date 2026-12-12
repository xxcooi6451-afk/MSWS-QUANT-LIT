"""Pin ``_compute_decay`` to its original pandas formulation.

The DataFrame branch used to rank both panels once per lag and then run
``corrwith(axis=1)``; that was the largest single item left in the mining
profile.  Ranking is row-wise, so the factor ranks can be computed once and
the forward-return ranks can be shifted, which is what the new code does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.ic_evaluator import _compute_decay


def _reference_decay(factor, forward_returns, lags, ic_mean_approx):
    """Verbatim copy of the original DataFrame branch."""
    decay_ic = {}
    for lag in lags:
        if lag == 0:
            continue
        common_idx = factor.index.intersection(forward_returns.index)
        f = factor.loc[common_idx]
        fw = forward_returns.loc[common_idx].shift(-lag)
        valid_count = (~(f.isna() | fw.isna())).sum(axis=1)
        ic = f.rank(axis=1).corrwith(fw.rank(axis=1), axis=1)
        ic = ic.where(valid_count >= 3)
        mean = float(ic.mean()) if not ic.empty else ic_mean_approx
        decay_ic[lag] = mean if np.isfinite(mean) else ic_mean_approx
    return decay_ic


def _panels(n_days=60, n_assets=25, nan_ratio=0.0, seed=5, offset=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days + offset, freq="B")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    factor = pd.DataFrame(rng.standard_normal((n_days + offset, n_assets)),
                          index=dates, columns=assets)
    forward = pd.DataFrame(
        rng.standard_normal((n_days + offset, n_assets)) * 0.01,
        index=dates, columns=assets)
    if nan_ratio:
        factor = factor.mask(rng.random(factor.shape) < nan_ratio)
        forward = forward.mask(rng.random(forward.shape) < nan_ratio)
    return factor, forward


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_decay_matches_reference(seed):
    factor, forward = _panels(seed=seed)
    lags = (1, 5, 20)
    got = _compute_decay(factor, forward, lags, 0.01)
    want = _reference_decay(factor, forward, lags, 0.01)
    assert got.keys() == want.keys()
    for lag in want:
        assert got[lag] == pytest.approx(want[lag], rel=1e-9, abs=1e-12)


def test_decay_with_nans_matches_reference():
    factor, forward = _panels(nan_ratio=0.15, seed=8)
    lags = (1, 3, 10)
    got = _compute_decay(factor, forward, lags, 0.02)
    want = _reference_decay(factor, forward, lags, 0.02)
    for lag in want:
        assert got[lag] == pytest.approx(want[lag], rel=1e-9, abs=1e-12)


def test_decay_with_partially_overlapping_indexes():
    factor, forward = _panels(n_days=40, seed=9)
    forward = forward.iloc[3:]          # only the tail overlaps
    lags = (1, 5)
    got = _compute_decay(factor, forward, lags, 0.03)
    want = _reference_decay(factor, forward, lags, 0.03)
    for lag in want:
        assert got[lag] == pytest.approx(want[lag], rel=1e-9, abs=1e-12)


def test_decay_falls_back_when_nothing_is_correlatable():
    factor, forward = _panels(n_days=30, n_assets=2, seed=10)
    got = _compute_decay(factor, forward, (1, 5), 0.123)
    # Only 2 assets per row -> below the 3-observation floor everywhere.
    assert got == {1: 0.123, 5: 0.123}


def test_decay_skips_lag_zero():
    factor, forward = _panels(n_days=20, seed=11)
    got = _compute_decay(factor, forward, (0, 2), 0.05)
    assert 0 not in got
    assert set(got) == {2}


# --- Series branch (this is what the mining pipeline actually calls) ------

def _reference_decay_series(factor, forward_returns, lags, ic_mean_approx):
    """Verbatim copy of the original Series branch."""
    decay_ic: dict[int, float] = {}
    for lag in lags:
        if lag == 0:
            continue
        f = factor.loc[~(factor.isna() | forward_returns.isna())]
        fw_shifted = forward_returns.shift(-lag)
        valid = ~(f.isna() | fw_shifted.isna())
        ic_vals = f.loc[valid].reset_index(drop=True)
        fw_vals = fw_shifted.loc[valid].reset_index(drop=True)
        if len(ic_vals) >= 3:
            f_mean, f_std = ic_vals.mean(), ic_vals.std(ddof=1)
            fw_mean, fw_std = fw_vals.mean(), fw_vals.std(ddof=1)
            f_std = f_std if f_std > 1e-12 else 1.0
            fw_std = fw_std if fw_std > 1e-12 else 1.0
            ic_arr = ((ic_vals - f_mean) / f_std) * (
                (fw_vals - fw_mean) / fw_std)
            decay_ic[lag] = float(np.nanmean(ic_arr))
        else:
            decay_ic[lag] = ic_mean_approx
    return decay_ic


def _intended_decay_series(factor, forward_returns, lags, ic_mean_approx):
    """Pairwise-complete IC decay: pair each factor value with the return it
    actually belongs to.

    The original built ``ic_vals`` from the rows where factor, return AND the
    shifted return are all present, but ``fw_vals`` from every row where the
    shifted return is present.  Those two sets only coincide when the factor
    has no NaNs; otherwise the positional product pairs them up wrongly and
    the normalisation uses a set that never enters the product.  This is the
    corrected pairing, and it is what ``_compute_decay`` now does.
    """
    index = factor.index.intersection(forward_returns.index)
    x = factor.loc[index].to_numpy(dtype=float)
    base = ~np.isnan(x) & ~np.isnan(
        forward_returns.loc[index].to_numpy(dtype=float))
    decay_ic: dict[int, float] = {}
    for lag in lags:
        if lag == 0:
            continue
        shifted = forward_returns.shift(-lag).reindex(index).to_numpy(
            dtype=float)
        valid = base & ~np.isnan(shifted)
        xv, yv = x[valid], shifted[valid]
        if xv.size >= 3:
            x_std = xv.std(ddof=1)
            y_std = yv.std(ddof=1)
            x_std = x_std if x_std > 1e-12 else 1.0
            y_std = y_std if y_std > 1e-12 else 1.0
            ic_arr = ((xv - xv.mean()) / x_std) * ((yv - yv.mean()) / y_std)
            decay_ic[lag] = float(np.nanmean(ic_arr))
        else:
            decay_ic[lag] = ic_mean_approx
    return decay_ic


def _series(n=300, nan_ratio=0.0, seed=21):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-03", periods=n, freq="B")
    factor = pd.Series(rng.standard_normal(n), index=index, name="f")
    forward = pd.Series(rng.standard_normal(n) * 0.01, index=index, name="r")
    if nan_ratio:
        factor = factor.mask(rng.random(n) < nan_ratio)
        forward = forward.mask(rng.random(n) < nan_ratio)
    return factor, forward


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_decay_series_matches_reference(seed):
    """With a complete factor the naive and corrected pairings coincide."""
    factor, forward = _series(seed=seed)
    lags = (1, 5, 20)
    got = _compute_decay(factor, forward, lags, 0.01)
    want = _reference_decay_series(factor, forward, lags, 0.01)
    assert got.keys() == want.keys()
    for lag in want:
        assert got[lag] == pytest.approx(want[lag], rel=1e-9, abs=1e-12)


def test_decay_series_with_nans_pairs_observations_correctly():
    factor, forward = _series(nan_ratio=0.2, seed=24)
    lags = (1, 3, 10)
    got = _compute_decay(factor, forward, lags, 0.02)
    want = _intended_decay_series(factor, forward, lags, 0.02)
    for lag in want:
        assert got[lag] == pytest.approx(want[lag], rel=1e-9, abs=1e-12)
    # And the old pairing really was different on this input - i.e. this test
    # is exercising the bug, not a coincidentally identical case.
    naive = _reference_decay_series(factor, forward, lags, 0.02)
    assert any(abs(naive[lag] - want[lag]) > 1e-6 for lag in lags)


def test_decay_series_short_input_falls_back():
    factor, forward = _series(n=4, seed=25)
    got = _compute_decay(factor, forward, (1, 5), 0.077)
    want = _reference_decay_series(factor, forward, (1, 5), 0.077)
    assert got == want
    # lag=5 leaves no usable pair on a 4-point series; lag=1 still has 3.
    assert got[5] == 0.077
    assert got[1] != 0.077


def test_decay_series_constant_factor_uses_fallback_std():
    index = pd.date_range("2022-01-03", periods=50, freq="B")
    factor = pd.Series(np.full(50, 3.0), index=index)
    forward = pd.Series(np.linspace(-1, 1, 50), index=index)
    got = _compute_decay(factor, forward, (2,), 0.0)
    want = _reference_decay_series(factor, forward, (2,), 0.0)
    assert got[2] == pytest.approx(want[2], rel=1e-9, abs=1e-12)
