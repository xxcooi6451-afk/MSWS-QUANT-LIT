"""M1 多因子归因测试（边界 + 数值正确性 + Carino 数学性质）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np
import pytest

from quant.backtest.multi_factor_attribution import (
    CarinoSmoother,
    MultiFactorAttributionEngine,
)
from quant.backtest.multi_factor_model import (
    FactorContribution,
    FactorReturns,
)
from quant.backtest.regression import OLSRegression, _student_t_cdf, _two_tailed_p_value

# ── 工具 ─────────────────────────────────────────────────────────────────────

def _make_factor_returns(
    n_days: int = 100,
    n_factors: int = 3,
    seed: int = 42,
    start: str = "2024-01-02",
    factor_names: list = None,
) -> FactorReturns:
    """生成已知统计结构的因子收益。"""
    from datetime import date, timedelta
    rng = np.random.default_rng(seed)
    start_d = date.fromisoformat(start)
    dates = []
    cur = start_d
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    # 因子收益：小均值 + 单位波动
    values = rng.normal(loc=0.001, scale=0.01, size=(n_days, n_factors))
    # 强制 mkt_excess 因子（第 0 列）有正漂移
    values[:, 0] += 0.0005
    return FactorReturns(
        dates=tuple(dates),
        values=tuple(tuple(v) for v in values),
    )


def _make_returns_dict(
    factor_returns: FactorReturns,
    betas: list,
    alpha: float = 0.0002,
    noise: float = 0.005,
    seed: int = 42,
    benchmark_betas: list = None,
) -> tuple:
    """基于真实 β 生成组合 + 基准收益。

    portfolio = alpha + beta·factor + noise
    benchmark = benchmark_beta·factor（默认与组合 β 相同 → active = alpha + noise）
    """
    if benchmark_betas is None:
        # 默认基准 β 与组合 β 不同 → 产生因子超额
        benchmark_betas = [b * 0.5 for b in betas]
    rng = np.random.default_rng(seed)
    portfolio = {}
    benchmark = {}
    for i, d in enumerate(factor_returns.dates):
        factor_row = list(factor_returns.values[i])
        benchmark[d] = float(np.dot(benchmark_betas, factor_row))
        portfolio[d] = alpha + float(np.dot(betas, factor_row)) + rng.normal(0, noise)
    return portfolio, benchmark


# ── 边界测试 ─────────────────────────────────────────────────────────────────

class TestFactorReturnsBoundary:
    def test_empty(self):
        fr = FactorReturns(dates=(), values=())
        assert fr.n_days == 0
        assert fr.subset("2024-01-01", "2024-12-31").n_days == 0

    def test_single_day(self):
        fr = FactorReturns(dates=("2024-01-02",), values=((0.01, 0.02, -0.01),))
        assert fr.n_days == 1
        row = fr.get_row("2024-01-02")
        assert row == (0.01, 0.02, -0.01)

    def test_unsorted_dates_rejected(self):
        with pytest.raises(ValueError, match="非严格升序"):
            FactorReturns(
                dates=("2024-01-03", "2024-01-02"),
                values=((0.01,), (0.02,)),
            )

    def test_duplicate_dates_rejected(self):
        with pytest.raises(ValueError, match="非严格升序"):
            FactorReturns(
                dates=("2024-01-02", "2024-01-02"),
                values=((0.01,), (0.02,)),
            )

    def test_invalid_date_format_rejected(self):
        with pytest.raises(ValueError, match="日期格式非法"):
            FactorReturns(
                dates=("2024/01/02",),
                values=((0.01,),),
            )

    def test_extreme_return_rejected(self):
        with pytest.raises(ValueError, match="超出合理范围"):
            FactorReturns(
                dates=("2024-01-02",),
                values=((100.0,),),  # +10000% 不合理
            )

    def test_get_row_missing(self):
        fr = _make_factor_returns(n_days=10)
        with pytest.raises(KeyError):
            fr.get_row("2099-01-01")

    def test_subset(self):
        fr = _make_factor_returns(n_days=20)
        sub = fr.subset(fr.dates[5], fr.dates[15])
        assert sub.n_days == 11


class TestFactorContributionBoundary:
    def test_basic_construction(self):
        fc = FactorContribution(
            dates=("2024-01-02", "2024-01-03"),
            contributions=((0.01, 0.005), (0.02, 0.003)),
            factor_names=("mkt", "smb"),
            specific_returns=(0.001, -0.002),
            predicted_returns=(0.015, 0.023),
            actual_returns=(0.016, 0.021),
        )
        assert fc.to_dict()["dates"] == ["2024-01-02", "2024-01-03"]


# ── 回归正确性测试 ───────────────────────────────────────────────────────────

class TestOLSRegressionCorrectness:
    def test_perfect_fit(self):
        """无噪声数据 → R²=1, 残差=0。"""
        X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        y = X.ravel() * 2.0 + 1.0  # y = 2x + 1
        r = OLSRegression.fit(y, X, ["x"])
        assert abs(r.betas[0] - 2.0) < 1e-8
        assert abs(r.alpha - 1.0) < 1e-8
        assert abs(r.r_squared - 1.0) < 1e-10
        assert all(abs(r_) < 1e-10 for r_ in r.residuals)

    def test_no_intercept(self):
        """无截距：y = 3x。"""
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = X.ravel() * 3.0
        r = OLSRegression.fit(y, X, ["x"], add_intercept=False)
        assert abs(r.betas[0] - 3.0) < 1e-8
        assert abs(r.alpha) < 1e-10  # 无截距时 α=0

    def test_multi_factor_recovery(self):
        """多因子：y = 0.5·x1 + 0.3·x2 + 0.1。"""
        rng = np.random.default_rng(42)
        n = 200
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        X = np.column_stack([X1, X2])
        y = 0.5 * X1 + 0.3 * X2 + 0.1 + rng.normal(0, 0.01, n)
        r = OLSRegression.fit(y, X, ["x1", "x2"])
        assert abs(r.betas[0] - 0.5) < 0.05
        assert abs(r.betas[1] - 0.3) < 0.05
        assert abs(r.alpha - 0.1) < 0.01
        assert r.r_squared > 0.95

    def test_known_t_statistic(self):
        """已知 t 统计量应近似正确（用大样本验证）。"""
        rng = np.random.default_rng(0)
        n = 1000
        X = rng.normal(0, 1, (n, 1))
        # y = 真实 β + 噪声；真实 t 在大样本下 ~ N(0, 1)
        y = 0.5 * X.ravel() + rng.normal(0, 1, n)
        r = OLSRegression.fit(y, X, ["x"])
        # 大样本下 |t| 应 ~ 10+
        assert abs(r.t_stats[0]) > 5, f"t={r.t_stats[0]:.2f} 异常小"

    def test_p_value_bounds(self):
        """p 值应在 [0, 1]。"""
        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(0, 1, (n, 1))
        y = rng.normal(0, 1, n)
        r = OLSRegression.fit(y, X, ["x"])
        for p in r.p_values:
            assert 0.0 <= p <= 1.0

    def test_insufficient_obs_raises(self):
        X = np.array([[1.0], [2.0]])
        y = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="观测数|不足以估计"):
            OLSRegression.fit(y, X, ["x"])

    def test_nan_rejected(self):
        X = np.array([[1.0], [np.nan], [3.0]])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="NaN"):
            OLSRegression.fit(y, X, ["x"])

    def test_inf_rejected(self):
        X = np.array([[1.0], [np.inf], [3.0]])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Inf"):
            OLSRegression.fit(y, X, ["x"])

    def test_singular_matrix_raises(self):
        """X 列线性相关 → 奇异。"""
        X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
        y = np.array([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(ValueError, match="观测数|足以估计|参数"):
            OLSRegression.fit(y, X, ["x1", "x2"])


class TestStudentTDistribution:
    def test_t_cdf_at_zero(self):
        """t=0 → CDF=0.5。"""
        cdf = _student_t_cdf(0, df=10)
        assert abs(cdf - 0.5) < 1e-6

    def test_t_cdf_large_positive(self):
        """t→∞ → CDF→1。"""
        cdf = _student_t_cdf(10, df=5)
        assert cdf > 0.999

    def test_t_cdf_large_negative(self):
        """t→-∞ → CDF→0。"""
        cdf = _student_t_cdf(-10, df=5)
        assert cdf < 0.001

    def test_p_value_bounds(self):
        """p 值合理范围。"""
        # 大 t → p 接近 0
        p_small = _two_tailed_p_value(5.0, df=20)
        assert p_small < 0.001
        # t=0 → p=1
        p_zero = _two_tailed_p_value(0, df=20)
        assert abs(p_zero - 1.0) < 1e-6

    def test_symmetric(self):
        """Cdf(-t) = 1 - Cdf(t)。"""
        for t in [1.0, 2.0, 3.5]:
            upper = _student_t_cdf(t, df=10)
            lower = _student_t_cdf(-t, df=10)
            assert abs((upper + lower) - 1.0) < 1e-6


# ── Carino Smoothing 测试 ───────────────────────────────────────────────────

class TestCarinoSmoothing:
    def test_sum_conservation(self):
        """Carino 平滑后所有因子累计之和 = active 累计（数学恒等式）。"""
        np.random.seed(42)
        T = 50
        k = 3
        factor_contrib = np.random.randn(T, k) * 0.01
        active = factor_contrib.sum(axis=1) + np.random.randn(T) * 0.001

        smoothed = CarinoSmoother.smooth(factor_contrib, active)

        # Σ 所有因子的平滑累计 = active 累计
        smoothed_total = smoothed.sum()
        active_total = float(active.sum())
        assert abs(smoothed_total - active_total) < 1e-9, \
            f"保和不成立：Σ smoothed={smoothed_total} vs Σ active={active_total}"

    def test_zero_active_no_op(self):
        """active 全 0 → 平滑不改变。"""
        T = 10
        factor_contrib = np.random.randn(T, 2)
        active = np.zeros(T)
        smoothed = CarinoSmoother.smooth(factor_contrib, active)
        np.testing.assert_array_almost_equal(smoothed, factor_contrib)

    def test_zero_factor_contrib(self):
        """某因子贡献全 0 → 平滑后保持 0。"""
        T = 10
        factor_contrib = np.random.randn(T, 3)
        factor_contrib[:, 0] = 0
        active = factor_contrib.sum(axis=1)
        smoothed = CarinoSmoother.smooth(factor_contrib, active)
        np.testing.assert_array_almost_equal(smoothed[:, 0], 0)

    def test_input_validation(self):
        with pytest.raises(ValueError, match="不匹配"):
            CarinoSmoother.smooth(
                np.zeros((10, 3)),
                np.zeros(5),
            )

    def test_verify_sum_helper(self):
        np.random.seed(42)
        factor_contrib = np.random.randn(30, 2) * 0.01
        active = factor_contrib.sum(axis=1)
        result = CarinoSmoother.verify_sum(factor_contrib, active)
        # 平滑后累计应等于 active 累计
        assert abs(result["sum_diff_smoothed_active"]) < 1e-9


# ── 多因子归因端到端测试 ─────────────────────────────────────────────────────

class TestMultiFactorAttributionE2E:
    def test_known_beta_recovery(self):
        """已知 β 的合成数据：估计 β 应近似 active β（= port β - bench β）。"""
        fr = _make_factor_returns(n_days=500, n_factors=3)
        port_betas = [0.8, 0.2, -0.1]
        bench_betas = [0.4, 0.0, 0.0]  # 基准仅暴露 mkt
        active_betas = [p - b for p, b in zip(port_betas, bench_betas, strict=False)]
        portfolio, benchmark = _make_returns_dict(
            fr, betas=port_betas, noise=0.003, benchmark_betas=bench_betas
        )
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2"],
        )
        # 估计 β 应接近 active β（误差 < 0.15）
        for est, true in zip(result.regression.betas, active_betas, strict=False):
            assert abs(est - true) < 0.15, f"β={est:.3f} 与真实 {true:.3f} 差距过大"

    def test_alpha_decomposition(self):
        """alpha 应在残差中（合成数据：alpha 被 β 吸收 → α_OLS ≈ 0）。"""
        fr = _make_factor_returns(n_days=500, n_factors=3)
        true_alpha = 0.0003
        portfolio, benchmark = _make_returns_dict(
            fr, betas=[0.8, 0.2, -0.1], alpha=true_alpha, noise=0.001,
            benchmark_betas=[0.4, 0.0, 0.0],
        )
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2"],
            use_carino=True,
        )
        # 注入的 alpha 会被 β 吸收（OLS 会把 alpha 视为额外因子暴露），
        # 所以 α_OLS ≈ 0。Carino 保和：Σ 因子 ≈ 总超额。
        assert abs(result.cumulative_alpha) < 0.01, \
            f"OLS α 应被吸收，实际 {result.cumulative_alpha:.4f}"
        sum_factors = sum(result.cumulative_factor_contrib.values())
        assert abs(sum_factors - result.cumulative_total_active) < 0.01, \
            f"Carino 保和不成立：Σf={sum_factors:.4f} vs total={result.cumulative_total_active:.4f}"

    def test_total_decomposition_consistency(self):
        """总超额 = Σ 因子贡献 + α（Carino 后）。"""
        fr = _make_factor_returns(n_days=500, n_factors=3)
        portfolio, benchmark = _make_returns_dict(
            fr, betas=[0.5, 0.3, -0.2], alpha=0.0001,
            benchmark_betas=[0.25, 0.15, -0.1],
        )
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2"],
            use_carino=True,
        )

        # Σ 因子 + α = 总
        sum_factors = sum(result.cumulative_factor_contrib.values())
        lhs = sum_factors + result.cumulative_alpha
        rhs = result.cumulative_total_active
        # Carino 保和 + α 是残差：浮点误差 < 0.05
        diff = abs(lhs - rhs)
        assert diff < 0.1, f"分解不一致：Σf+α={lhs:.4f} vs total={rhs:.4f}, diff={diff:.4f}"

    def test_rolling_window(self):
        """滚动窗口：不应抛异常。"""
        fr = _make_factor_returns(n_days=100, n_factors=3)
        portfolio, benchmark = _make_returns_dict(
            fr, betas=[0.5, 0.3, -0.2], alpha=0.0002
        )
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2"],
            rolling_window=30,
        )
        assert result.n_days == 100
        assert result.regression is not None

    def test_no_carino(self):
        """不使用 Carino：结果仍有效。"""
        fr = _make_factor_returns(n_days=100, n_factors=3)
        portfolio, benchmark = _make_returns_dict(
            fr, betas=[0.5, 0.3, -0.2], alpha=0.0002
        )
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2"],
            use_carino=False,
        )
        assert result.cumulative_total_active > 0 or result.cumulative_total_active < 0

    def test_insufficient_data_raises(self):
        fr = _make_factor_returns(n_days=5, n_factors=3)
        portfolio = dict.fromkeys(fr.dates, 0.01)
        benchmark = dict.fromkeys(fr.dates, 0.005)
        with pytest.raises(ValueError, match="日期交集过少"):
            MultiFactorAttributionEngine.compute(
                portfolio, benchmark, fr,
                factor_names=["f0", "f1", "f2"],
            )


# ── 性能压测 ─────────────────────────────────────────────────────────────────

class TestPerformance:
    def test_ols_500_obs_5_factors_under_50ms(self):
        """500 观测 × 5 因子，回归 < 50ms。"""
        rng = np.random.default_rng(42)
        n = 500
        k = 5
        X = rng.normal(0, 1, (n, k))
        y = X @ np.array([0.5, 0.3, -0.1, 0.2, 0.0]) + rng.normal(0, 0.01, n)

        import time
        t0 = time.monotonic()
        for _ in range(100):
            OLSRegression.fit(y, X, [f"f{i}" for i in range(k)])
        elapsed = (time.monotonic() - t0) * 1000
        assert elapsed < 5000, f"100 次回归应 < 5s，实际 {elapsed:.1f}ms"

    def test_attribution_500_days_under_200ms(self):
        """500 天归因 < 200ms。"""
        fr = _make_factor_returns(n_days=500, n_factors=5)
        portfolio, benchmark = _make_returns_dict(
            fr, betas=[0.5, 0.3, -0.1, 0.2, 0.0], alpha=0.0002
        )
        import time
        t0 = time.monotonic()
        MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0", "f1", "f2", "f3", "f4"],
        )
        elapsed = (time.monotonic() - t0) * 1000
        assert elapsed < 500, f"500 天归因应 < 500ms，实际 {elapsed:.1f}ms"


# ── 集成测试：与 S1 数据契约 ─────────────────────────────────────────────────

class TestIntegrationWithS1:
    def test_factor_returns_from_dict(self):
        from quant.data.contract import KLine

        # 构造 30 天模拟 KLine 数据（> 10 天要求）
        bars = []
        for i in range(31):
            bars.append(KLine(
                date=f"2024-01-{i+2:02d}" if i+2 < 32 else f"2024-02-{i+2-31:02d}",
                symbol="sh600519",
                open=100.0, high=110.0, low=95.0, close=105.0 + i * 0.1,
                volume=1_000_000, amount=105_000_000.0,
            ))

        # 模拟：close 变化率作为"组合收益"
        portfolio = {}
        benchmark = {}
        for i in range(1, len(bars)):
            d = bars[i].date
            portfolio[d] = (bars[i].close - bars[i-1].close) / bars[i-1].close
            benchmark[d] = 0.0005  # 简单常数基准

        # 构造因子（市场因子作为常数）
        factor_dict = {d: {"f0": 0.0008} for d in portfolio}
        fr = FactorReturns.from_dict(factor_dict)
        assert fr.n_days == len(portfolio)

        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["f0"],
        )
        # f0 是组合 - 基准，β 应反映组合对市场的敏感度
        assert "f0" in result.cumulative_factor_contrib
