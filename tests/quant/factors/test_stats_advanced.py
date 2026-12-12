"""直测 quant.factors.stats.advanced（统计修正与稳健标准误），此前仅 11.6% 覆盖。

覆盖：purged K-Fold、聚类稳健标准误、多重检验修正（Bonferroni/Holm/BH/BY）、
Newey-West HAC 标准误、自相关有效样本量。
"""
from __future__ import annotations

import numpy as np
import pytest

from quant.factors.stats.advanced import (
    autocorr_adjustment,
    clustered_standard_errors,
    multiple_testing_correction,
    newey_west_se,
    purged_kfold_cv,
)


def _ar1(n=400, rho=0.85, seed=0):
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + eps[i]
    return out


def _design(n=200, k=2, seed=7):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n)] + [rng.normal(size=n) for _ in range(k - 1)])
    e = rng.normal(size=n)
    return X, e


def _hc0_se(X, residuals):
    u = residuals[:, None] * X
    bread = np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(bread @ (u.T @ u) @ bread))


class TestMultipleTestingCorrection:
    def test_bonferroni_scales_by_count(self):
        p = np.array([0.001, 0.01, 0.02, 0.04])
        out = multiple_testing_correction(p, method="bonferroni")
        np.testing.assert_allclose(out, np.minimum(p * 4, 1.0))

    def test_bonferroni_clips_at_one(self):
        out = multiple_testing_correction(np.array([0.4, 0.5]), method="bonferroni")
        np.testing.assert_allclose(out, [0.8, 1.0])

    def test_holm_is_step_down(self):
        p = np.array([0.001, 0.02, 0.03, 0.2])
        out = multiple_testing_correction(p, method="holm")
        np.testing.assert_allclose(out, [0.004, 0.06, 0.06, 0.2])

    def test_bh_matches_reversed_cumulative_min(self):
        p = np.array([0.01, 0.02, 0.03, 0.04])
        out = multiple_testing_correction(p, method="bh")
        raw = np.minimum(p * 4 / np.arange(1, 5), 1.0)
        np.testing.assert_allclose(out, np.minimum.accumulate(raw[::-1])[::-1])

    def test_by_applies_harmonic_factor(self):
        p = np.array([0.01, 0.02, 0.03, 0.04])
        out = multiple_testing_correction(p, method="by")
        harmonic = sum(1.0 / i for i in range(1, 5))
        raw = np.minimum(p * 4 * harmonic / np.arange(1, 5), 1.0)
        np.testing.assert_allclose(out, np.minimum.accumulate(raw[::-1])[::-1])

    def test_by_is_more_conservative_than_bh(self):
        p = np.array([0.01, 0.2, 0.3, 0.4, 0.5])
        bh = multiple_testing_correction(p, method="bh")
        by = multiple_testing_correction(p, method="by")
        assert np.all(by >= bh - 1e-12)

    def test_aliases_resolve(self):
        p = np.array([0.01, 0.5])
        np.testing.assert_allclose(
            multiple_testing_correction(p, method="fdr"),
            multiple_testing_correction(p, method="bh"),
        )
        np.testing.assert_allclose(
            multiple_testing_correction(p, method="benjamini-hochberg"),
            multiple_testing_correction(p, method="bh"),
        )
        np.testing.assert_allclose(
            multiple_testing_correction(p, method="benjamini-yekutieli"),
            multiple_testing_correction(p, method="by"),
        )

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            multiple_testing_correction(np.array([0.5]), method="nope")

    def test_output_is_monotone_in_sorted_order(self):
        p = np.array([0.3, 0.01, 0.2, 0.005, 0.15])
        for method in ("bonferroni", "holm", "bh", "by"):
            out = multiple_testing_correction(p, method=method)
            order = np.argsort(p)
            assert np.all(np.diff(out[order]) >= -1e-12), method

    def test_bh_repairs_non_monotone_raw_values(self):
        # p/(i+1) 递减时，BH 必须把调整值抬回单调非降
        p = np.array([0.01, 0.012, 0.05])
        out = multiple_testing_correction(p, method="bh")
        np.testing.assert_allclose(out, [0.03, 0.03, 0.05])

    def test_empty_input(self):
        assert multiple_testing_correction(np.array([])).size == 0

    def test_nan_is_conservative_and_restored(self):
        p = np.array([0.01, np.nan, 0.02])
        out = multiple_testing_correction(p, method="bonferroni")
        assert np.isnan(out[1])
        np.testing.assert_allclose(out[[0, 2]], [0.03, 0.06])

    def test_alpha_does_not_change_adjusted_pvalues(self):
        # 调整后的 p 值与 alpha 无关（alpha 由调用方用于最终判定）
        p = np.array([0.01, 0.02, 0.03])
        np.testing.assert_allclose(
            multiple_testing_correction(p, method="bh", alpha=0.05),
            multiple_testing_correction(p, method="bh", alpha=0.5),
        )


class TestPurgedKFoldCV:
    def test_rejects_bad_n_splits(self):
        with pytest.raises(ValueError):
            purged_kfold_cv(100, n_splits=1)

    def test_rejects_bad_embargo(self):
        with pytest.raises(ValueError):
            purged_kfold_cv(100, embargo_pct=1.0)
        with pytest.raises(ValueError):
            purged_kfold_cv(100, embargo_pct=-0.1)

    def test_folds_partition_every_sample_as_test(self):
        splits = purged_kfold_cv(100, n_splits=5, embargo_pct=0.0)
        assert len(splits) == 5
        seen = np.sort(np.concatenate([np.asarray(test) for _, test in splits]))
        np.testing.assert_array_equal(seen, np.arange(100))

    def test_uneven_split_covers_all_samples(self):
        splits = purged_kfold_cv(103, n_splits=5, embargo_pct=0.0)
        seen = np.sort(np.concatenate([np.asarray(test) for _, test in splits]))
        np.testing.assert_array_equal(seen, np.arange(103))

    def test_train_never_overlaps_test(self):
        for train, test in purged_kfold_cv(120, n_splits=5, embargo_pct=0.05):
            assert not set(np.asarray(train).tolist()) & set(np.asarray(test).tolist())

    def test_embargo_pct_applies_on_both_sides(self):
        splits = purged_kfold_cv(100, n_splits=5, embargo_pct=0.5)
        train, test = splits[2]          # 中间折，两侧都有空间
        embargo = int(len(test) * 0.5)
        blocked = set(range(int(test.min()) - embargo, int(test.max()) + 1 + embargo))
        assert blocked.isdisjoint(set(np.asarray(train).tolist()))

    def test_far_samples_stay_in_train(self):
        splits = purged_kfold_cv(100, n_splits=5, embargo_pct=0.02)
        train, _ = splits[2]
        assert 0 in set(np.asarray(train).tolist())

    def test_zero_embargo_keeps_neighbours(self):
        splits = purged_kfold_cv(100, n_splits=5, embargo_pct=0.0)
        train, test = splits[2]
        assert int(test.min()) - 1 in set(np.asarray(train).tolist())

    def test_shuffle_is_deterministic_with_seed(self):
        a = purged_kfold_cv(60, n_splits=3, shuffle=True, random_state=11)
        b = purged_kfold_cv(60, n_splits=3, shuffle=True, random_state=11)
        for (ta, sea), (tb, seb) in zip(a, b, strict=False):
            np.testing.assert_array_equal(ta, tb)
            np.testing.assert_array_equal(sea, seb)
        c = purged_kfold_cv(60, n_splits=3, shuffle=True, random_state=12)
        assert not np.array_equal(np.asarray(a[0][1]), np.asarray(c[0][1]))


class TestClusteredStandardErrors:
    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            clustered_standard_errors(np.ones((10, 2)), np.ones(9), np.ones(10))

    def test_single_cluster_falls_back_to_hc0(self):
        X, e = _design()
        se = clustered_standard_errors(X, e, np.zeros(len(e)))
        np.testing.assert_allclose(se, _hc0_se(X, e))

    def test_two_clusters_are_positive_and_finite(self):
        X, e = _design()
        clusters = np.array([0] * 100 + [1] * 100)
        se = clustered_standard_errors(X, e, clusters)
        assert np.all(np.isfinite(se))
        assert np.all(se > 0)

    def test_within_cluster_correlation_inflates_se(self):
        rng = np.random.default_rng(3)
        n_groups, width = 40, 10
        n = n_groups * width
        # 回归量与残差都带簇级共同成分 → 簇内相关使聚类标准误显著大于 HC0
        cluster_effect = rng.normal(size=n_groups)
        x = np.repeat(cluster_effect, width) + 0.1 * rng.normal(size=n)
        X = np.column_stack([np.ones(n), x])
        e = np.repeat(cluster_effect, width) + 0.05 * rng.normal(size=n)
        clusters = np.repeat(np.arange(n_groups), width)
        se_cluster = clustered_standard_errors(X, e, clusters)
        se_hc0 = _hc0_se(X, e)
        assert se_cluster[1] > se_hc0[1]

    def test_accepts_pandas_series_clusters(self):
        import pandas as pd

        X, e = _design()
        clusters = pd.Series([0] * 100 + [1] * 100)
        se = clustered_standard_errors(X, e, clusters)
        assert se.shape == (X.shape[1],)

    def test_returns_one_se_per_feature(self):
        X, e = _design(k=4)
        se = clustered_standard_errors(X, e, np.arange(len(e)) % 5)
        assert se.shape == (4,)


class TestNeweyWestSE:
    def test_negative_lag_raises(self):
        X, e = _design()
        with pytest.raises(ValueError):
            newey_west_se(X, e, lag=-1)

    def test_lag_zero_matches_hc0(self):
        X, e = _design()
        np.testing.assert_allclose(newey_west_se(X, e, lag=0), _hc0_se(X, e))

    def test_lag_clamped_to_sample_size(self):
        X, e = _design(n=20)
        se = newey_west_se(X, e, lag=999)
        assert np.all(np.isfinite(se))

    def test_bartlett_kernel_weights_decay(self):
        X, e = _design()
        se_lag1 = newey_west_se(X, e, lag=1, kernel="bartlett")
        se_lag5 = newey_west_se(X, e, lag=5, kernel="bartlett")
        # 加入更多滞后项后标准误应变化
        assert not np.allclose(se_lag1, se_lag5)

    def test_kernel_argument_changes_result(self):
        X, e = _design()
        bartlett = newey_west_se(X, e, lag=4, kernel="bartlett")
        uniform = newey_west_se(X, e, lag=4, kernel="uniform")
        parzen = newey_west_se(X, e, lag=4, kernel="parzen")
        assert not np.allclose(bartlett, uniform)
        assert not np.allclose(bartlett, parzen)

    def test_unknown_kernel_raises(self):
        X, e = _design()
        with pytest.raises(ValueError):
            newey_west_se(X, e, lag=2, kernel="nope")

    def test_standard_errors_are_positive(self):
        X, e = _design(k=3)
        se = newey_west_se(X, e, lag=3)
        assert np.all(se > 0)


class TestAutocorrAdjustment:
    def test_short_series_returns_length(self):
        assert autocorr_adjustment(np.array([1.0, 2.0, 3.0])) == 3.0

    def test_constant_series_returns_length(self):
        assert autocorr_adjustment(np.ones(50)) == 50.0

    def test_iid_series_effective_size_near_length(self):
        rng = np.random.default_rng(0)
        n_eff = autocorr_adjustment(rng.normal(size=500))
        assert 0.7 * 500 <= n_eff <= 500

    def test_positive_autocorrelation_reduces_effective_size(self):
        n_eff = autocorr_adjustment(_ar1(n=500, rho=0.85))
        assert n_eff < 0.4 * 500

    def test_max_lag_limits_the_correction(self):
        series = _ar1(n=400, rho=0.85)
        small = autocorr_adjustment(series, max_lag=1)
        large = autocorr_adjustment(series, max_lag=50)
        assert small > large

    def test_max_lag_zero_disables_adjustment(self):
        series = _ar1(n=200, rho=0.85)
        assert autocorr_adjustment(series, max_lag=0) == 200.0

    def test_method_switches_kernel(self):
        series = _ar1(n=400, rho=0.85)
        bartlett = autocorr_adjustment(series, max_lag=10, method="bartlett")
        uniform = autocorr_adjustment(series, max_lag=10, method="uniform")
        assert not np.isclose(bartlett, uniform)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            autocorr_adjustment(_ar1(n=100), max_lag=5, method="nope")

    def test_never_below_one(self):
        rng = np.random.default_rng(5)
        series = np.cumsum(rng.normal(size=300))
        assert autocorr_adjustment(series) >= 1.0

    def test_undefined_correlation_is_treated_as_zero(self):
        # 常量段会让 corrcoef 返回 NaN，应退化为 0 而不是把结果污染成 NaN
        series = np.concatenate([np.zeros(95), np.arange(1.0, 6.0)])
        n_eff = autocorr_adjustment(series, max_lag=5)
        assert np.isfinite(n_eff)
        assert 1.0 <= n_eff <= 100.0
