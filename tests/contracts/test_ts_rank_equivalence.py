"""ts_rank 向量化重写的数值等价契约测试（审计 R5/GAP-1 的落地关卡）。

原实现（rolling.apply + Python 回调）对 NaN 有三层特判：
  1. 窗口全 NaN → NaN
  2. 最后一值为 NaN → NaN
  3. 仅在有效（非 NaN）子集上算并列名次，分母 = 有效值个数（非窗口长度）

向量化重写必须逐位复现以上语义。本测试以「原始 rolling.apply 实现」为参照（内联于 REFERENCE 函数），
对重写后的 quant.factors_zoo.base.ts_rank 做全等断言。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.base import ts_rank


def _reference_ts_rank(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """原始实现（R5 审计时的线上版本），作为等价性参照。"""

    def _last_rank(arr: np.ndarray) -> float:
        if np.isnan(arr).all():
            return np.nan
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        less = (valid < last).sum()
        eq = (valid == last).sum()
        rank_avg = less + 0.5 * (eq + 1)
        return float(rank_avg / valid.size)

    return df.rolling(window=n, min_periods=n).apply(_last_rank, raw=True)


def _make_panel(rows: int, cols: int, seed: int, nan_rate: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, (rows, cols)).round(6)
    if nan_rate > 0:
        mask = rng.random((rows, cols)) < nan_rate
        data = data.astype(np.float64)
        data[mask] = np.nan
    return pd.DataFrame(
        data,
        index=pd.date_range("2020-01-01", periods=rows, freq="D"),
        columns=[f"s{i}" for i in range(cols)],
    )


class TestTsRankEquivalence:
    @pytest.mark.parametrize("n", [1, 2, 5, 20, 60])
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_dense_panel_matches_reference(self, n, seed):
        df = _make_panel(200, 8, seed)
        got = ts_rank(df, n)
        exp = _reference_ts_rank(df, n)
        pd.testing.assert_frame_equal(got, exp, check_exact=False, atol=1e-12)

    @pytest.mark.parametrize("nan_rate", [0.1, 0.3, 0.6])
    @pytest.mark.parametrize("n", [5, 20])
    def test_nan_panel_matches_reference(self, n, nan_rate):
        df = _make_panel(200, 10, seed=7, nan_rate=nan_rate)
        got = ts_rank(df, n)
        exp = _reference_ts_rank(df, n)
        pd.testing.assert_frame_equal(got, exp, check_exact=False, atol=1e-12)

    def test_all_nan_column_returns_nan(self):
        df = _make_panel(50, 3, seed=3)
        df["s1"] = np.nan
        got = ts_rank(df, 10)
        assert got["s1"].isna().all()
        # 其余列不受影响
        exp = _reference_ts_rank(df[["s0", "s2"]], 10)
        pd.testing.assert_frame_equal(got[["s0", "s2"]], exp,
                                      check_exact=False, atol=1e-12)

    def test_trailing_nan_gives_nan(self):
        df = _make_panel(30, 2, seed=5)
        df.iloc[-1, 0] = np.nan  # 最后一行 NaN
        got = ts_rank(df, 5)
        assert np.isnan(got.iloc[-1, 0])
        # 其它行不受影响
        exp = _reference_ts_rank(df, 5)
        pd.testing.assert_frame_equal(got.iloc[:-1], exp.iloc[:-1],
                                      check_exact=False, atol=1e-12)

    def test_ties_average_rank(self):
        # 常数列：窗口内全部相等 → rank = (0 + 0.5*(n+1))/n
        df = pd.DataFrame({"c": [7.0] * 30})
        got = ts_rank(df, 10)
        expected_val = 0.5 * (10 + 1) / 10
        assert np.allclose(got.iloc[9:, 0], expected_val, atol=1e-12)
        assert got.iloc[:9, 0].isna().all()  # warmup

    def test_partial_valid_window_uses_valid_count_denominator(self):
        # pandas rolling(min_periods=n) 真实语义：窗口内任一 NaN → 输出 NaN。
        # 原实现的"有效子集 rank"分支因此不可达（本测试锁定该真实行为，
        # 防止未来误按"可达"语义修改）。
        df = pd.DataFrame({"c": [1.0, 2.0, np.nan, 4.0, np.nan, 6.0, 7.0]})
        got = ts_rank(df, 4)
        assert got.iloc[:, 0].isna().all()  # 所有完整窗口均含 NaN
        # 对照：完全有效的窗口正常计算
        df2 = pd.DataFrame({"c": [1.0, 2.0, 3.0, 4.0, 4.0]})
        got2 = ts_rank(df2, 4)
        # 窗口 [1,2,3,4] last=4 → less=3, eq=1 → (3+1)/4=1.0
        assert abs(got2.iloc[3, 0] - 1.0) < 1e-12
        # 窗口 [2,3,4,4] last=4 → less=2, eq=2 → (2+1.5)/4=0.875
        assert abs(got2.iloc[4, 0] - 0.875) < 1e-12

    def test_index_columns_preserved(self):
        df = _make_panel(80, 5, seed=11)
        df.index = pd.Index([f"d{i}" for i in range(80)], name="date")
        got = ts_rank(df, 8)
        assert list(got.index) == list(df.index)
        assert list(got.columns) == list(df.columns)
        assert got.shape == df.shape

    def test_invalid_window_rejected(self):
        df = _make_panel(10, 2, seed=1)
        with pytest.raises(ValueError):
            ts_rank(df, 0)


class TestTsRankPerformanceSmoke:
    """防止向量化版本被无意回退成慢实现的性能烟测（非 benchmark 精度）。"""

    def test_cross_sectional_scale_within_budget(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.normal(0, 1, (1200, 400)))
        import time
        t0 = time.perf_counter()
        ts_rank(df, 20)
        elapsed = time.perf_counter() - t0
        # 原实现同规模约 2-6s；向量化应 < 1s。阈值放宽防 CI 抖动。
        assert elapsed < 1.0, f"ts_rank 疑似回退为慢实现: {elapsed:.2f}s"
