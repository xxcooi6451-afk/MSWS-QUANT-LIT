"""Round 12 rolling.apply hotspot vectorization contracts."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.backtest.strategies.mean_reversion import boll_squeeze
from quant.factors_zoo import base as factor_base

ROOT = Path(__file__).resolve().parents[2]
ALPHA_029 = ROOT / "quant/factors_zoo/zoo/alpha101/alpha_029.py"
ALPHA_081 = ROOT / "quant/factors_zoo/zoo/alpha101/alpha_081.py"
BOLL_SQUEEZE = ROOT / "quant/backtest/strategies/mean_reversion/boll_squeeze.py"


def _make_panel(rows: int, cols: int, seed: int, nan_rate: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(1.0, 0.2, (rows, cols)).round(6)
    if nan_rate:
        values = values.astype(np.float64)
        values[rng.random(values.shape) < nan_rate] = np.nan
    return pd.DataFrame(
        values,
        index=pd.date_range("2020-01-01", periods=rows, freq="D"),
        columns=[f"s{index}" for index in range(cols)],
    )


def _reference_rolling_prod(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.rolling(window=n, min_periods=n).apply(np.prod, raw=True)


def _reference_lower_quartile(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(window=n, min_periods=n).apply(
        lambda values: sorted(values)[len(values) // 4], raw=True
    )


def test_rolling_apply_hotspots_are_removed():
    for path in (ALPHA_029, ALPHA_081, BOLL_SQUEEZE):
        source = path.read_text(encoding="utf-8")
        assert ".apply(" not in source, f"{path} still uses rolling.apply"
    assert "ts_prod" in ALPHA_029.read_text(encoding="utf-8")
    assert "delta(close - 1.0, 5)" in ALPHA_029.read_text(encoding="utf-8")
    assert "ts_prod" in ALPHA_081.read_text(encoding="utf-8")
    assert "_rolling_lower_quartile" in BOLL_SQUEEZE.read_text(encoding="utf-8")


def test_ts_prod_is_available_and_equivalent():
    assert hasattr(factor_base, "ts_prod"), "factor_base must expose vectorized ts_prod"
    ts_prod = factor_base.ts_prod

    for n in (1, 2, 5, 15):
        dense = _make_panel(120, 8, seed=n)
        pd.testing.assert_frame_equal(
            ts_prod(dense, n),
            _reference_rolling_prod(dense, n),
            check_exact=False,
            atol=1e-12,
        )

        with_nan = _make_panel(120, 8, seed=n + 10, nan_rate=0.15)
        pd.testing.assert_frame_equal(
            ts_prod(with_nan, n),
            _reference_rolling_prod(with_nan, n),
            check_exact=False,
            atol=1e-12,
        )

    values = pd.DataFrame(
        {
            "a": [2.0, -3.0, 0.0, np.nan, 4.0, 5.0],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    got = ts_prod(values, 3)
    expected = pd.DataFrame(
        {
            "a": [np.nan, np.nan, 0.0, np.nan, np.nan, np.nan],
            "b": [np.nan, np.nan, 6.0, 24.0, 60.0, 120.0],
        }
    )
    pd.testing.assert_frame_equal(got, expected)


def test_ts_prod_rejects_invalid_window_and_preserves_empty_shape():
    assert hasattr(factor_base, "ts_prod")
    ts_prod = factor_base.ts_prod
    frame = pd.DataFrame(index=[0, 1, 2], columns=[])
    pd.testing.assert_frame_equal(ts_prod(frame, 2), frame)
    with pytest.raises(ValueError):
        ts_prod(_make_panel(10, 2, seed=1), 0)


def test_boll_lower_quartile_matches_nearest_rank_reference():
    assert hasattr(boll_squeeze, "_rolling_lower_quartile")
    rolling_lower = boll_squeeze._rolling_lower_quartile

    rng = np.random.default_rng(42)
    for n in (1, 4, 5, 20, 60):
        values = pd.Series(rng.normal(0.0, 1.0, 240).round(6))
        pd.testing.assert_series_equal(
            rolling_lower(values, n),
            _reference_lower_quartile(values, n),
            check_names=False,
        )

        values.iloc[rng.choice(len(values), size=30, replace=False)] = np.nan
        pd.testing.assert_series_equal(
            rolling_lower(values, n),
            _reference_lower_quartile(values, n),
            check_names=False,
        )

    ties = pd.Series([4.0, 1.0, 3.0, 2.0, 5.0, 4.0, 1.0, 2.0])
    got = rolling_lower(ties, 4)
    expected = _reference_lower_quartile(ties, 4)
    pd.testing.assert_series_equal(got, expected, check_names=False)
    assert got.iloc[4] == 2.0
    assert got.iloc[7] == 2.0


def test_alpha_029_compute_matches_original_formula():
    from quant.factors_zoo.base import delta, rank, scale, ts_min, ts_rank
    from quant.factors_zoo.zoo.alpha101 import alpha_029

    rng = np.random.default_rng(29)
    close = pd.DataFrame(
        100.0 + rng.random((80, 6)).round(6) * 10.0,
        columns=[f"s{index}" for index in range(6)],
    )
    panel = {"close": close, "volume": close * 1000.0}
    returns = close.pct_change()

    inner = rank(rank(-1.0 * rank(delta(close - 1.0, 5))))
    inner = ts_min(inner, 2)
    inner = inner.rolling(window=1, min_periods=1).sum()
    inner = np.log(inner.where(inner > 0))
    inner = scale(inner)
    inner = rank(rank(inner))
    inner = inner.rolling(window=1, min_periods=1).apply(np.prod, raw=True)
    expected = ts_min(inner, 5) + ts_rank(
        (-1.0 * returns).shift(6), 5
    )

    pd.testing.assert_frame_equal(
        alpha_029.compute(panel), expected, check_exact=False, atol=1e-12
    )


def test_vectorized_hotspots_meet_performance_smoke_budget():
    assert hasattr(factor_base, "ts_prod")
    ts_prod = factor_base.ts_prod
    panel = _make_panel(700, 120, seed=7)
    started = time.perf_counter()
    ts_prod(panel, 15)
    elapsed_prod = time.perf_counter() - started
    assert elapsed_prod < 0.5, f"ts_prod疑似回退为逐窗口实现: {elapsed_prod:.3f}s"

    assert hasattr(boll_squeeze, "_rolling_lower_quartile")
    values = pd.Series(np.random.default_rng(8).normal(0.0, 1.0, 5000))
    started = time.perf_counter()
    boll_squeeze._rolling_lower_quartile(values, 60)
    elapsed_quantile = time.perf_counter() - started
    assert elapsed_quantile < 0.5, (
        f"rolling lower quartile疑似回退为逐窗口实现: {elapsed_quantile:.3f}s"
    )
