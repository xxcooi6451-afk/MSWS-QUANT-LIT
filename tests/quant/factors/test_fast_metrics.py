"""Correctness tests for the vectorized (fast) factor metrics."""
import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm


@pytest.fixture()
def data():
    rng = np.random.default_rng(9)
    T, N = 200, 50
    fv = rng.normal(0, 1, (T, N))
    rv = rng.normal(0, 0.01, (T, N))
    return fv, rv


def _reference_rank_ic(fv, rv, min_periods):
    """Loop-based reference implementation."""
    T = fv.shape[0]
    out = np.full(T, np.nan)
    for i in range(T):
        f = fv[i]
        r = rv[i]
        mask = ~(np.isnan(f) | np.isnan(r))
        if mask.sum() < min_periods:
            continue
        fr = pd.Series(f[mask]).rank().to_numpy()
        rr = pd.Series(r[mask]).rank().to_numpy()
        if fr.std() == 0 or rr.std() == 0:
            continue
        out[i] = np.corrcoef(fr, rr)[0, 1]
    return out


def test_rowwise_corr_matches_numpy(data):
    fv, rv = data
    got = fm.rowwise_corr(fv, rv, min_periods=5)
    ref = np.array([
        np.corrcoef(fv[i], rv[i])[0, 1] for i in range(fv.shape[0])
    ])
    assert np.allclose(got, ref, atol=1e-10)


def test_rank_ic_matches_reference(data):
    fv, rv = data
    got = fm.rank_ic_series(fv, rv, min_periods=20)
    ref = _reference_rank_ic(fv, rv, 20)
    mask = ~np.isnan(ref)
    assert mask.sum() > 0
    assert np.allclose(got[mask], ref[mask], atol=1e-10)


def test_panel_rank_ic_uses_the_same_vectorized_semantics(data):
    fv, rv = data
    got = fm.rank_ic_series_panel(fv, rv, min_periods=20)
    expected = fm.rank_ic_series(fv, rv, min_periods=20)
    assert np.allclose(got, expected, equal_nan=True, atol=1e-12)

    with pytest.raises(ValueError, match="same shape"):
        fm.rank_ic_series_panel(fv, rv[:-1])


def test_icir_matches_manual(data):
    fv, rv = data
    ics = fm.rank_ic_series(fv, rv, min_periods=20)
    valid = ics[~np.isnan(ics)]
    expected = float(np.mean(valid) / np.std(valid))
    assert fm.compute_icir(fv, rv, min_periods=20) == pytest.approx(expected, abs=1e-12)


def test_constant_factor_gives_zero_icir(data):
    _, rv = data
    const = np.ones((rv.shape[0], rv.shape[1]))
    assert fm.compute_icir(const, rv, min_periods=20) == 0.0


def test_decay_matches_loop_reference(data):
    fv, rv = data
    got = fm.compute_decay(fv, rv, method="spearman")

    max_lag = min(60, fv.shape[0] - 1)
    lag_ics = []
    for lag in range(1, max_lag + 1):
        ics = _reference_rank_ic(fv[:-lag], rv[lag:], 10)
        v = ics[~np.isnan(ics)]
        lag_ics.append(float(np.mean(v)) if len(v) >= 10 else 0.0)
    arr = np.asarray(lag_ics)
    if arr[0] == 0.0:
        expected = 0.0
    else:
        n = np.clip(arr / arr[0], 0, 1)
        expected = float(np.trapezoid(n) / len(n))
    assert got == pytest.approx(expected, abs=1e-10)


def test_decay_honours_explicit_min_periods():
    factor = np.tile(np.arange(15, dtype=float), (12, 1))
    returns = np.random.default_rng(19).normal(size=(12, 15))

    assert fm.compute_decay(factor, returns, max_lag=2) != 0.0
    assert fm.compute_decay(factor, returns, min_periods=16, max_lag=2) == 0.0


def test_turnover_bounds(data):
    fv, _ = data
    t = fm.compute_turnover(fv, min_periods=10)
    assert 0.0 <= t <= 2.0


def test_nan_heavy_factor(data):
    fv, rv = data
    fv = fv.copy()
    fv[:100, :] = np.nan
    icir = fm.compute_icir(fv, rv, min_periods=20)
    assert np.isfinite(icir)
