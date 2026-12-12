"""核心滚动算子向量化等价与性能契约。

`ts_argmax` / `ts_argmin` / `decay_linear` 是因子库全量计算的公共底层算子，
必须同时满足两件事：

1. 与历史 `rolling.apply` 实现逐位等价（NaN、warmup、短序列、并列值）；
2. 在生产规模面板上保持向量化性能，禁止回退为 Python 逐窗口回调。
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.base import decay_linear, ts_argmax, ts_argmin


def _make_panel(rows: int, cols: int, seed: int, nan_rate: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, (rows, cols)).round(6)
    if nan_rate:
        data = data.astype(np.float64)
        data[rng.random(data.shape) < nan_rate] = np.nan
    return pd.DataFrame(
        data,
        index=pd.date_range("2020-01-01", periods=rows, freq="D"),
        columns=[f"s{index}" for index in range(cols)],
    )


def _rolling_apply(df: pd.DataFrame, n: int, callback) -> pd.DataFrame:
    return df.rolling(window=n, min_periods=n).apply(callback, raw=True)


def _reference_ts_argmax(df: pd.DataFrame, n: int) -> pd.DataFrame:
    def callback(values: np.ndarray) -> float:
        if np.isnan(values).all():
            return np.nan
        filled = np.where(np.isnan(values), -np.inf, values)
        return float(np.argmax(filled))

    return _rolling_apply(df, n, callback)


def _reference_ts_argmin(df: pd.DataFrame, n: int) -> pd.DataFrame:
    def callback(values: np.ndarray) -> float:
        if np.isnan(values).all():
            return np.nan
        filled = np.where(np.isnan(values), np.inf, values)
        return float(np.argmin(filled))

    return _rolling_apply(df, n, callback)


def _reference_decay_linear(df: pd.DataFrame, n: int) -> pd.DataFrame:
    weights = np.arange(n, 0, -1, dtype=np.float64)
    weights /= weights.sum()

    def callback(values: np.ndarray) -> float:
        if np.isnan(values).any():
            return np.nan
        return float(np.dot(values, weights))

    return _rolling_apply(df, n, callback)


class TestTsArgOperatorsEquivalence:
    @pytest.mark.parametrize("n", [1, 2, 5, 20, 60])
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_dense_panel_matches_reference(self, n, seed):
        df = _make_panel(200, 8, seed)
        pd.testing.assert_frame_equal(
            ts_argmax(df, n), _reference_ts_argmax(df, n), check_exact=False, atol=1e-12
        )
        pd.testing.assert_frame_equal(
            ts_argmin(df, n), _reference_ts_argmin(df, n), check_exact=False, atol=1e-12
        )

    @pytest.mark.parametrize("nan_rate", [0.1, 0.3, 0.6])
    @pytest.mark.parametrize("n", [5, 20])
    def test_nan_panel_matches_reference(self, n, nan_rate):
        df = _make_panel(200, 10, seed=7, nan_rate=nan_rate)
        pd.testing.assert_frame_equal(
            ts_argmax(df, n), _reference_ts_argmax(df, n), check_exact=False, atol=1e-12
        )
        pd.testing.assert_frame_equal(
            ts_argmin(df, n), _reference_ts_argmin(df, n), check_exact=False, atol=1e-12
        )

    def test_all_nan_column_is_nan(self):
        df = _make_panel(50, 3, seed=3)
        df["s1"] = np.nan
        assert ts_argmax(df, 10)["s1"].isna().all()
        assert ts_argmin(df, 10)["s1"].isna().all()

    def test_ties_use_first_position(self):
        df = pd.DataFrame({"c": [1.0, 9.0, 9.0, 1.0, 2.0, 9.0]})
        assert ts_argmax(df, 4).iloc[3, 0] == 1.0
        assert ts_argmin(df, 4).iloc[3, 0] == 0.0

    def test_warmup_and_short_series_are_nan(self):
        df = _make_panel(6, 2, seed=5)
        for func in (ts_argmax, ts_argmin):
            got = func(df, 4)
            assert got.iloc[:3].isna().all().all()
            assert got.iloc[3:].notna().all().all()
        for func in (ts_argmax, ts_argmin):
            got = func(df, 7)
            assert got.isna().all().all()

    def test_empty_frame_shape_is_preserved(self):
        df = pd.DataFrame(index=pd.date_range("2020-01-01", periods=3), columns=[])
        for func in (ts_argmax, ts_argmin, lambda frame, n: decay_linear(frame, n)):
            got = func(df, 2)
            assert got.shape == (3, 0)
            assert list(got.index) == list(df.index)

    def test_index_columns_preserved(self):
        df = _make_panel(80, 5, seed=11)
        df.index = pd.Index([f"d{index}" for index in range(80)], name="date")
        for func in (ts_argmax, ts_argmin, decay_linear):
            got = func(df, 8)
            assert list(got.index) == list(df.index)
            assert list(got.columns) == list(df.columns)
            assert got.shape == df.shape

    @pytest.mark.parametrize("func", [ts_argmax, ts_argmin, decay_linear])
    def test_invalid_window_rejected(self, func):
        df = _make_panel(10, 2, seed=1)
        with pytest.raises(ValueError):
            func(df, 0)


class TestDecayLinearEquivalence:
    @pytest.mark.parametrize("n", [1, 2, 5, 20, 60])
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_dense_panel_matches_reference(self, n, seed):
        df = _make_panel(200, 8, seed)
        pd.testing.assert_frame_equal(
            decay_linear(df, n),
            _reference_decay_linear(df, n),
            check_exact=False,
            atol=1e-12,
        )

    @pytest.mark.parametrize("nan_rate", [0.1, 0.3, 0.6])
    @pytest.mark.parametrize("n", [5, 20])
    def test_nan_panel_matches_reference(self, n, nan_rate):
        df = _make_panel(200, 10, seed=7, nan_rate=nan_rate)
        pd.testing.assert_frame_equal(
            decay_linear(df, n),
            _reference_decay_linear(df, n),
            check_exact=False,
            atol=1e-12,
        )

    def test_any_nan_in_window_returns_nan(self):
        df = pd.DataFrame({"c": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0]})
        got = decay_linear(df, 3)
        assert got.iloc[[0, 1, 2, 3], 0].isna().all()
        assert got.iloc[[4, 5], 0].notna().all()

    def test_known_weighted_values(self):
        df = pd.DataFrame({"c": [1.0, 2.0, 3.0]})
        got = decay_linear(df, 3)
        expected = (3.0 * 1.0 + 2.0 * 2.0 + 1.0 * 3.0) / 6.0
        assert np.isclose(got.iloc[2, 0], expected, atol=1e-12)
        assert got.iloc[:2, 0].isna().all()


class TestTsOperatorPerformanceSmoke:
    """防止公共底层算子回退为 rolling.apply 的性能烟测。"""

    @pytest.mark.parametrize(
        ("func", "name"),
        [(ts_argmax, "ts_argmax"), (ts_argmin, "ts_argmin"), (decay_linear, "decay_linear")],
    )
    def test_cross_sectional_scale_within_budget(self, func, name):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.normal(0, 1, (1200, 400)))
        started = time.perf_counter()
        func(df, 20)
        elapsed = time.perf_counter() - started
        assert elapsed < 0.8, f"{name} 疑似回退为逐窗口慢实现: {elapsed:.2f}s"
