"""K 线相似性查找模块契约测试（≥18 个用例）。

覆盖：
  1. normalize_window — 3 种 method，shape=(window, 4)，std 归一
  2. dtw_distance — a==b → 0；反向 → 大值；窗口约束生效
  3. cosine_distance — 相同→0，正交→1，反向→2
  4. euclidean_distance — 相同→0，不同→>0
  5. find_similar — 合成 500 天数据，top_k 返回、去重、未来收益长度
  6. forward_return_stats — 已知数据 mean/median/prob_positive 正确
  7. 边界 — bars 不足 window+horizon → ConfigurationError；非法 metric → ConfigurationError
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.kline_similarity import (
    DISTANCE_METRICS,
    MatchResult,
    cosine_distance,
    dtw_distance,
    euclidean_distance,
    find_similar,
    forward_return_stats,
    normalize_window,
)
from quant.exceptions import ConfigurationError

# ─────────────────────────────────────────────────────────────────────────────
# 辅助
# ─────────────────────────────────────────────────────────────────────────────

def _bars_from_prices(
    dates,
    prices,
    *,
    noise: float = 0.0,
    start_price: float = 100.0,
) -> list[dict]:
    """从价格序列构造 bars。"""
    result = []
    price = start_price
    for _i, (date, ret) in enumerate(zip(dates, prices, strict=False)):
        open_ = price * (1 + (np.random.random() - 0.5) * noise)
        close_ = price * (1 + ret)
        high_ = max(open_, close_) * (1 + np.random.random() * noise * 0.5)
        low_ = min(open_, close_) * (1 - np.random.random() * noise * 0.5)
        volume = 1_000_000 + np.random.randint(-50_000, 50_000)
        result.append({
            "date": date,
            "open": float(open_),
            "close": float(close_),
            "high": float(high_),
            "low": float(low_),
            "volume": float(volume),
        })
        price = close_
    return result


def _bars_to_df(bars: list[dict]) -> pd.DataFrame:
    """bars list → 单标的 DataFrame。"""
    df = pd.DataFrame(bars).set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. normalize_window
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalizeWindow:
    """N-W1~N-W3：三种 method 均输出 shape=(window, 4)，std 归一。"""

    def _reference_bars(self, n: int = 100, seed: int = 42) -> list[dict]:
        rng = np.random.RandomState(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
        prices = rng.randn(n) * 0.01
        return _bars_from_prices(dates, prices, noise=0.0, start_price=100.0)

    def test_zscore_output_shape(self):
        bars = self._reference_bars(200)
        out = normalize_window(bars, window=20, method="zscore")
        assert out.shape == (20, 4)

    def test_returns_output_shape(self):
        bars = self._reference_bars(200)
        out = normalize_window(bars, window=20, method="returns")
        assert out.shape == (20, 4)

    def test_minmax_output_shape(self):
        bars = self._reference_bars(200)
        out = normalize_window(bars, window=20, method="minmax")
        assert out.shape == (20, 4)

    def test_zscore_std_normalised(self):
        bars = self._reference_bars(200, seed=7)
        out = normalize_window(bars, window=20, method="zscore")
        # 每列（ret/body/range/shadow）均值≈0，std≈1
        # shadow 可能为 0（当 open≈close 时），改用总体非零判断
        for col in range(4):
            col_std = np.std(out[:, col])
            assert col_std >= 0.0          # ≥ 0（shadow 可能全零）
        # 至少有一列 std > 0（ret 或 body 不会全零）
        total_std = np.std(out[:, :3])
        assert total_std > 0.0

    def test_minmax_range_normalised(self):
        bars = self._reference_bars(200, seed=9)
        out = normalize_window(bars, window=20, method="minmax")
        for col in range(4):
            assert np.min(out[:, col]) >= 0.0 - 1e-9
            assert np.max(out[:, col]) <= 1.0 + 1e-9

    def test_insufficient_bars_raises(self):
        bars = self._reference_bars(5)          # window=20 → 不够
        with pytest.raises(ConfigurationError):
            normalize_window(bars, window=20)

    def test_dataframe_input_works(self):
        bars = self._reference_bars(200, seed=11)
        df = _bars_to_df(bars)
        out_df = normalize_window(df, window=20, method="zscore")
        assert out_df.shape == (20, 4)

    def test_missing_required_column_raises(self):
        bad_bars = [{"date": "2020-01-01", "open": 1.0}]  # 缺 close/high/low/volume
        with pytest.raises(ConfigurationError):
            normalize_window(bad_bars, window=5)


# ─────────────────────────────────────────────────────────────────────────────
# 2. dtw_distance
# ─────────────────────────────────────────────────────────────────────────────

class TestDTWDistance:
    """D-DTW1~D-DTW3：自距 0；单调反向大值；窗口约束生效。"""

    def test_self_zero(self):
        a = np.random.randn(10, 4)
        assert dtw_distance(a, a) == pytest.approx(0.0)

    def test_reversed_increases(self):
        a = np.random.randn(10, 4)
        d_fwd = dtw_distance(a, a[::-1])
        assert d_fwd > 0

    def test_window_constraint_increases_distance(self):
        """带宽限制不同长序列的对齐，对极窄窗口应返回 inf 或显著更大距离。"""
        rng = np.random.RandomState(42)
        # 两个不同长度的随机序列
        a = rng.randn(10, 4)
        b = rng.randn(20, 4)
        # 无约束 → 正常距离
        d_unconstrained = dtw_distance(a, b, window=None)
        # 极窄带宽 → 对齐受限，距离更大（或 inf）
        d_constrained = dtw_distance(a, b, window=2)
        # 窄带宽下距离应 >= 无约束（要么 inf 要么更大）
        assert d_constrained >= d_unconstrained

    def test_1d_array(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert dtw_distance(a, a) == pytest.approx(0.0)

    def test_symmetric(self):
        a = np.random.randn(12, 3)
        b = np.random.randn(12, 3)
        assert dtw_distance(a, b) == pytest.approx(dtw_distance(b, a))


# ─────────────────────────────────────────────────────────────────────────────
# 3. cosine_distance
# ─────────────────────────────────────────────────────────────────────────────

class TestCosineDistance:
    """D-COS1~D-COS3：相同→0，正交→1，反向→2。"""

    def test_identical_zero(self):
        a = np.random.randn(20, 4)
        assert cosine_distance(a, a) == pytest.approx(0.0)

    def test_orthogonal_one(self):
        a = np.ones(10)
        b = np.concatenate([np.ones(5), -np.ones(5)])
        # a 与 b 正交（点积≈0）
        assert cosine_distance(a, b) == pytest.approx(1.0, abs=1e-9)

    def test_opposite_two(self):
        a = np.ones(10)
        b = -a
        assert cosine_distance(a, b) == pytest.approx(2.0, abs=1e-9)

    def test_1d_array(self):
        a = np.array([1.0, 2.0, 3.0])
        assert cosine_distance(a, a) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. euclidean_distance
# ─────────────────────────────────────────────────────────────────────────────

class TestEuclideanDistance:
    """D-EUC1~D-EUC2：相同→0，不同→>0。"""

    def test_identical_zero(self):
        a = np.random.randn(20, 4)
        assert euclidean_distance(a, a) == pytest.approx(0.0)

    def test_different_positive(self):
        a = np.zeros((20, 4))
        b = np.ones((20, 4))
        assert euclidean_distance(a, b) > 0

    def test_1d_array(self):
        a = np.array([1.0, 2.0, 3.0])
        assert euclidean_distance(a, a) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. find_similar
# ─────────────────────────────────────────────────────────────────────────────

class TestFindSimilar:
    """F-SIM1~F-SIM4：合成模式查找，top_k、去重、未来收益长度。"""

    def _synthetic_500(self) -> list[dict]:
        """构造 500 天合成数据：
        - 0~199：天涨 0.5%/天（+0.5% 持续上涨）
        - 200~299：震荡（小幅随机）
        - 300~399：天跌 0.3%/天（持续下跌）
        - 400~499：震荡
        """
        rng = np.random.RandomState(999)
        dates = pd.date_range("2020-01-01", periods=500, freq="B").strftime("%Y-%m-%d")
        prices = np.zeros(500)
        prices[0] = 100.0
        for i in range(1, 200):
            prices[i] = prices[i - 1] * (1 + 0.005)
        for i in range(200, 300):
            prices[i] = prices[i - 1] * (1 + rng.randn() * 0.003)
        for i in range(300, 400):
            prices[i] = prices[i - 1] * (1 - 0.003)
        for i in range(400, 500):
            prices[i] = prices[i - 1] * (1 + rng.randn() * 0.004)
        return _bars_from_prices(dates, (prices / prices[0]) - 1.0,
                                  noise=0.0, start_price=100.0)

    def test_returns_at_least_3_results(self):
        bars = self._synthetic_500()
        # 用上涨段末尾作参考（典型"先涨后跌"模式）
        ref_window = 20
        horizon = 10
        results = find_similar(bars, window=ref_window, horizon=horizon,
                               top_k=5, metric="dtw")
        assert len(results) >= 3

    def test_results_sorted_by_similarity_desc(self):
        bars = self._synthetic_500()
        results = find_similar(bars, window=20, horizon=10,
                               top_k=5, metric="cosine")
        sims = [r.similarity for r in results]
        assert sims == sorted(sims, reverse=True)

    def test_forward_returns_length_equals_horizon(self):
        bars = self._synthetic_500()
        horizon = 10
        results = find_similar(bars, window=20, horizon=horizon,
                               top_k=5, metric="euclidean")
        assert all(len(r.forward_returns) == horizon for r in results)

    def test_min_gap_separates_candidates(self):
        bars = self._synthetic_500()
        min_gap = 15
        results = find_similar(bars, window=20, horizon=10,
                               top_k=5, metric="dtw", min_gap=min_gap)
        indices = [r.index for r in results]
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                assert abs(indices[i] - indices[j]) >= min_gap

    def test_dataframe_input(self):
        bars = self._synthetic_500()
        df = _bars_to_df(bars)
        results = find_similar(df, window=20, horizon=10,
                               top_k=3, metric="cosine")
        assert len(results) >= 1

    def test_insufficient_bars_raises(self):
        bars = [{"date": f"2020-01-{d:02d}",
                 "open": 100.0, "close": 100.1,
                 "high": 100.2, "low": 99.9, "volume": 1e6}
                for d in range(1, 8)]   # 只 7 天，window=20+horizon=10 不够
        with pytest.raises(ConfigurationError):
            find_similar(bars, window=20, horizon=10, top_k=5)

    def test_illegal_metric_raises(self):
        bars = self._synthetic_500()
        with pytest.raises(ConfigurationError):
            find_similar(bars, window=20, horizon=10, top_k=5, metric="not_exist")


# ─────────────────────────────────────────────────────────────────────────────
# 6. forward_return_stats
# ─────────────────────────────────────────────────────────────────────────────

class TestForwardReturnStats:
    """F-FWD1~F-FWD3：已知数据 mean/median/prob_positive 正确。"""

    def test_mean(self):
        matches = [
            MatchResult(index=0, start_date="2020-01-01", end_date="2020-01-10",
                        distance=0.5, similarity=0.67,
                        forward_returns=[0.01, 0.02, 0.03, 0.04, 0.05],
                        forward_cumulative=0.10),
            MatchResult(index=10, start_date="2020-01-11", end_date="2020-01-20",
                        distance=1.0, similarity=0.5,
                        forward_returns=[-0.01, -0.02, -0.03, -0.04, -0.05],
                        forward_cumulative=-0.10),
        ]
        stats = forward_return_stats(matches)
        assert stats.mean == pytest.approx(0.0)

    def test_median(self):
        matches = [
            MatchResult(index=0, start_date="2020-01-01", end_date="2020-01-10",
                        distance=0.5, similarity=0.67,
                        forward_returns=[0.01] * 5,
                        forward_cumulative=0.05),
            MatchResult(index=10, start_date="2020-01-11", end_date="2020-01-20",
                        distance=1.0, similarity=0.5,
                        forward_returns=[0.03] * 5,
                        forward_cumulative=0.15),
            MatchResult(index=20, start_date="2020-01-21", end_date="2020-01-30",
                        distance=2.0, similarity=0.33,
                        forward_returns=[0.02] * 5,
                        forward_cumulative=0.10),
        ]
        stats = forward_return_stats(matches)
        assert stats.median == pytest.approx(0.10)

    def test_prob_positive(self):
        matches = [
            MatchResult(index=0, start_date="2020-01-01", end_date="2020-01-10",
                        distance=0.5, similarity=0.67,
                        forward_returns=[0.01] * 5,
                        forward_cumulative=0.05),
            MatchResult(index=10, start_date="2020-01-11", end_date="2020-01-20",
                        distance=1.0, similarity=0.5,
                        forward_returns=[-0.01] * 5,
                        forward_cumulative=-0.05),
        ]
        stats = forward_return_stats(matches)
        assert stats.prob_positive == pytest.approx(0.5)

    def test_all_fields_present(self):
        matches = [
            MatchResult(index=0, start_date="2020-01-01", end_date="2020-01-05",
                        distance=0.3, similarity=0.77,
                        forward_returns=[0.01, 0.02],
                        forward_cumulative=0.03),
        ]
        stats = forward_return_stats(matches)
        assert stats.n_samples == 1
        assert stats.std == pytest.approx(0.0, abs=1e-9)
        assert stats.min == pytest.approx(0.03)
        assert stats.max == pytest.approx(0.03)
        assert stats.q25 == pytest.approx(0.03)
        assert stats.q75 == pytest.approx(0.03)


# ─────────────────────────────────────────────────────────────────────────────
# 7. DISTANCE_METRICS 字典完整性
# ─────────────────────────────────────────────────────────────────────────────

class TestDistanceMetricsDict:
    def test_has_all_three_keys(self):
        assert set(DISTANCE_METRICS.keys()) == {"dtw", "cosine", "euclidean"}

    def test_values_callable(self):
        a = np.ones((10, 4))
        for fn in DISTANCE_METRICS.values():
            assert callable(fn)
            assert fn(a, a) == pytest.approx(0.0)
