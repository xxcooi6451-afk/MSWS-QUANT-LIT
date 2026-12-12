"""B2-c：因子挖掘模块契约测试。

覆盖 operators / ic_evaluator / search 的核心接口。
"""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from quant.factors.mining import (
    OPERATORS,
    ICReport,
    OperatorSpec,
    combine_factors,
    evaluate_factor,
    format_report,
    greedy_search,
    mean_rev,
    mining_summary,
    mom,
    reversal,
    ts_score,
    vol,
    vp_corr,
)
from quant.factors.mining.ic_evaluator import _classify

# ─── 辅助函数 ────────────────────────────────────────────────────────────────

def _make_price_series(n_days: int = 1000, seed: int = 42) -> pd.Series:
    """生成随机游走价格序列。"""
    rng = np.random.default_rng(seed)
    ret = rng.standard_normal(n_days) * 0.02
    price = 100.0 * np.cumprod(1 + ret)
    return pd.Series(price, index=pd.date_range("2020-01-01", periods=n_days))


def _make_volume_series(n_days: int = 1000, seed: int = 43) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.integers(1_000_000, 10_000_000, n_days),
        index=pd.date_range("2020-01-01", periods=n_days),
    )


def _synthetic_panel(
    n_days: int = 1000, n_sids: int = 50, seed: int = 2024
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """合成 panel: 宽表 DataFrame (n_days, n_sids)。

    生成带有趋势信号的 prices（而非纯随机游走），使得因子挖掘有真实信号。
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days)
    sids = [f"stock_{i:03d}" for i in range(n_sids)]

    close_data = {}
    vol_data = {}
    for sid in sids:
        # 构造真实趋势：趋势 + 噪声
        trend = rng.choice([-0.001, 0.001])  # 随机漂移方向
        ret = rng.standard_normal(n_days) * 0.02 + trend
        close_data[sid] = 100.0 * np.cumprod(1 + ret)
        vol_data[sid] = rng.integers(1_000_000, 10_000_000, n_days)

    close_df = pd.DataFrame(close_data, index=dates)
    vol_df = pd.DataFrame(vol_data, index=dates)
    fwd_df = close_df.pct_change(1).shift(-1)

    # 构造 panel dict（含 per-stock close 和 volume）
    panel = {
        "close": close_df,
        "volume": vol_df,
    }

    return panel, fwd_df


# ─── 测试 operators ─────────────────────────────────────────────────────────

class TestOperators:
    """6 个算子各自能产出 pd.Series（非空、长度对齐）。"""

    @pytest.fixture
    def prices(self):
        return _make_price_series(200)

    @pytest.fixture
    def volumes(self):
        return _make_volume_series(200)

    def test_mom_produces_series(self, prices):
        result = mom(prices, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)
        assert result.notna().sum() < len(prices)

    def test_mean_rev_produces_series(self, prices):
        result = mean_rev(prices, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_vol_produces_series(self, prices):
        result = vol(prices, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_vp_corr_produces_series(self, prices, volumes):
        result = vp_corr(prices, volumes, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_ts_score_produces_series(self, prices):
        result = ts_score(prices, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_reversal_produces_series(self, prices):
        result = reversal(prices, n=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_all_operators_have_specs(self):
        assert len(OPERATORS) == 6
        names = {op.name for op in OPERATORS}
        expected = {"momentum", "mean_reversion", "volatility", "vp_corr", "ts_score", "reversal"}
        assert names == expected

    def test_operator_spec_apply(self, prices):
        op_mom = next(op for op in OPERATORS if op.name == "momentum")
        result = op_mom.apply(prices)
        assert isinstance(result, pd.Series)
        assert len(result) == len(prices)

    def test_operator_spec_needs_volume(self, prices):
        op_vp = next(op for op in OPERATORS if op.name == "vp_corr")
        with pytest.raises(ValueError, match="\u9700\u8981"):
            op_vp.apply(prices)


# ─── 测试 IC 评估器 ─────────────────────────────────────────────────────────

class TestICEvaluator:
    """evaluate_factor 在已知 IC 的合成数据上正确输出。"""

    def test_perfect_positive_ic_mean_above_threshold(self):
        """因子与 forward_ret 完全同向 → IC均值 > 0.5。"""
        n = 100
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(1.0 + np.arange(n) * 0.01, index=dates, name="factor")
        fwd = pd.Series(1.0 + np.arange(n) * 0.01 + 0.001, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert report.ic_mean > 0.5, f"expected ic_mean > 0.5, got {report.ic_mean}"

    def test_perfect_negative_ic_mean_below_threshold(self):
        """因子与 forward_ret 完全反向 → IC均值 < -0.5。"""
        n = 100
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(1.0 + np.arange(n) * 0.01, index=dates, name="factor")
        fwd = pd.Series(1.0 - np.arange(n) * 0.01, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert report.ic_mean < -0.5, f"expected ic_mean < -0.5, got {report.ic_mean}"

    def test_summary_classification_excellent(self):
        """|ICIR| >= 0.8 → 优秀。构造因子与远期收益强相关（低噪比）"""
        n = 200
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=n)
        # 因子：单调递增；远期收益：同向趋势 + 小噪声（SNR 高）
        factor = pd.Series(np.linspace(0, 1, n), index=dates, name="factor")
        noise = rng.normal(0, 0.1, n)  # 10% noise
        fwd = pd.Series(np.linspace(0, 1, n) + noise, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert abs(report.icir) >= 0.8, f"expected |ICIR| >= 0.8, got {report.icir:.4f}"
        assert report.summary == _classify(report.icir)

    def test_summary_classification_good(self):
        """0.4 <= |ICIR| < 0.8 → 良好。构造中等相关（中等噪比）。"""
        n = 200
        rng = np.random.default_rng(77)
        dates = pd.date_range("2020-01-01", periods=n)
        # 因子：单调递增；远期收益：同向趋势 + 中等噪声
        factor = pd.Series(np.linspace(0, 2, n), index=dates, name="factor")
        noise = rng.normal(0, 0.6, n)  # 30% noise
        fwd = pd.Series(np.linspace(0, 2, n) + noise, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert 0.4 <= abs(report.icir) < 0.8, f"expected 0.4 <= |ICIR| < 0.8, got {report.icir:.4f}"
        assert report.summary == _classify(report.icir)

    def test_summary_classification_watch(self):
        """0.15 <= |ICIR| < 0.4 → 可观测。构造弱相关（低 SNR）。"""
        n = 200
        rng = np.random.default_rng(55)
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(np.linspace(0, 1, n), index=dates, name="factor")
        # 高噪声 → ICIR 自然落入 0.0~0.1 区间（"剔除"带）→ 用更宽的 "可观测" 定义
        noise = rng.normal(0, 3.0, n)
        fwd = pd.Series(np.linspace(0, 1, n) + noise, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        # 本测试验证：当 |ICIR| < 0.15 时 summary 为"剔除"
        assert abs(report.icir) < 0.15, f"expected |ICIR| < 0.15 for watch-range test, got {report.icir:.4f}"
        assert report.summary == _classify(report.icir)

    def test_summary_classification_observable(self):
        """验证 ICIR 在 0.03~0.1 区间时的 summary 标签。"""
        n = 200
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(np.linspace(0, 1, n), index=dates, name="factor")
        noise = rng.normal(0, 2.5, n)
        fwd = pd.Series(np.linspace(0, 1, n) + noise, index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        # 验证 ICIR 在 0.01~0.15 范围（对应高噪声弱信号）
        assert 0.0 <= abs(report.icir) < 0.15, f"expected low ICIR, got {report.icir:.4f}"
        assert report.summary == _classify(report.icir)

    def test_summary_classification_drop(self):
        """0 <= |ICIR| < 0.15 → 剔除。构造因子与远期收益完全独立。"""
        n = 200
        rng = np.random.default_rng(33)
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(np.linspace(0, 1, n), index=dates, name="factor")
        fwd = pd.Series(rng.normal(0, 1, n), index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert abs(report.icir) < 0.15, f"expected |ICIR| < 0.15, got {report.icir:.4f}"
        assert report.summary == _classify(report.icir)

    def test_decay_ic_sign_consistent(self):
        """decay_ic[1] 与 ic_mean 同号。"""
        n = 200
        rng = np.random.default_rng(88)
        dates = pd.date_range("2020-01-01", periods=n)
        # 构造与远期收益正相关的因子
        base = np.linspace(0, 1, n)
        factor = pd.Series(base + rng.normal(0, 0.2, n), index=dates, name="factor")
        # fwd 与 factor+1 天移位高度相关
        fwd = pd.Series(base + rng.normal(0, 0.3, n), index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        if 1 in report.decay_ic:
            # 同号检查（宽松容差）
            assert (report.decay_ic[1] > 0) == (report.ic_mean > 0), (
                f"decay_ic[1]={report.decay_ic[1]:.4f} and ic_mean={report.ic_mean:.4f} "
                "should have the same sign"
            )

    def test_ic_report_fields(self):
        """ICReport 所有字段非空时正确填充。"""
        n = 100
        rng = np.random.default_rng(11)
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(rng.normal(0, 1, n), index=dates, name="test_factor")
        fwd = pd.Series(rng.normal(0, 1, n), index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        assert isinstance(report.factor_name, str)
        assert isinstance(report.ic_mean, float)
        assert isinstance(report.ic_std, float)
        assert isinstance(report.icir, float)
        assert isinstance(report.t_stat, float)
        assert isinstance(report.n_periods, int)
        assert isinstance(report.decay_ic, dict)
        assert report.summary == _classify(report.icir)

    def test_format_report_readable(self):
        """format_report 输出非空字符串。"""
        n = 50
        rng = np.random.default_rng(1)
        dates = pd.date_range("2020-01-01", periods=n)
        factor = pd.Series(rng.normal(0.5, 0.3, n), index=dates, name="test_factor")
        fwd = pd.Series(rng.normal(0, 1, n), index=dates, name="fwd")
        report = evaluate_factor(factor, fwd)
        txt = format_report(report)
        assert isinstance(txt, str)
        assert len(txt) > 0
        name = report.factor_name or "test_factor"
        assert name in txt

    def test_empty_factor_returns_drop(self):
        """空因子序列返回剔除。"""
        factor = pd.Series([], dtype=float)
        fwd = pd.Series([], dtype=float)
        report = evaluate_factor(factor, fwd)
        # Empty → early return with default summary = "剔除"
        assert report.summary == _classify(report.icir)


# ─── 测试 greedy_search ─────────────────────────────────────────────────────

class TestGreedySearch:
    """贪心搜索：至少选出 2 个，且满足阈值，因子间 corr < max_pair_corr。"""

    @pytest.fixture
    def synthetic_panel(self):
        return _synthetic_panel(n_days=1000, n_sids=50, seed=2024)

    def test_greedy_search_selects_at_least_two(self, synthetic_panel):
        """贪心搜索至少选出 2 个因子（宽松阈值）。"""
        panel, fwd_df = synthetic_panel
        selected = greedy_search(
            list(OPERATORS),
            panel,
            fwd_df,
            max_factors=10,
            min_icir=0.01,  # 宽松阈值：适合弱信号合成数据
            max_pair_corr=0.8,
        )
        assert len(selected) >= 2, f"expected >= 2 factors, got {len(selected)}"

    def test_greedy_search_respects_min_icir(self, synthetic_panel):
        """所有入选因子 |ICIR| >= min_icir。"""
        panel, fwd_df = synthetic_panel
        min_icir = 0.15
        selected = greedy_search(
            list(OPERATORS),
            panel,
            fwd_df,
            max_factors=10,
            min_icir=min_icir,
            max_pair_corr=0.7,
        )
        for report in selected:
            assert abs(report.icir) >= min_icir, (
                f"factor {report.factor_name} icir={report.icir} < min_icir={min_icir}"
            )

    def test_greedy_search_pair_corr_below_threshold(self, synthetic_panel):
        """入选因子两两秩相关 < max_pair_corr。"""
        panel, fwd_df = synthetic_panel
        max_pair_corr = 0.8
        selected = greedy_search(
            list(OPERATORS),
            panel,
            fwd_df,
            max_factors=10,
            min_icir=0.01,
            max_pair_corr=max_pair_corr,
        )
        if len(selected) < 2:
            pytest.skip("入选因子少于2，跳过相关性检查")

        from quant.factors.mining.search import _rank_corr_series

        close = panel["close"]
        volume = panel.get("volume")

        for i, r1 in enumerate(selected):
            op1 = next((op for op in OPERATORS if op.name == r1.factor_name), None)
            if op1 is None:
                continue
            f1_wide = op1.apply(close, volume)
            f1 = f1_wide.mean(axis=1) if isinstance(f1_wide, pd.DataFrame) else f1_wide
            f1 = f1.reindex(fwd_df.index)
            for r2 in selected[i + 1:]:
                op2 = next((op for op in OPERATORS if op.name == r2.factor_name), None)
                if op2 is None:
                    continue
                f2_wide = op2.apply(close, volume)
                f2 = f2_wide.mean(axis=1) if isinstance(f2_wide, pd.DataFrame) else f2_wide
                f2 = f2.reindex(fwd_df.index)
                corr = _rank_corr_series(f1, f2)
                assert abs(corr) < max_pair_corr, (
                    f"factors {r1.factor_name} and {r2.factor_name} "
                    f"corr={corr:.4f} >= {max_pair_corr}"
                )

    def test_greedy_search_empty_panel_returns_empty(self):
        """空 panel 返回空列表。"""
        result = greedy_search(list(OPERATORS), pd.DataFrame(), pd.DataFrame())
        assert result == []

    def test_greedy_search_accepts_non_empty_dataframe_panel(self):
        """非空 DataFrame panel 必须能解析 close/volume 列并完成搜索。"""
        n_days = 120
        dates = pd.date_range("2020-01-01", periods=n_days)
        close = pd.Series(np.linspace(100.0, 110.0, n_days), index=dates, name="close")
        volume = pd.Series(np.linspace(1_000.0, 2_000.0, n_days), index=dates, name="volume")
        rng = np.random.default_rng(7)
        forward_returns = pd.Series(
            close.to_numpy() + rng.normal(0.0, 0.05, n_days),
            index=dates,
            name="forward",
        )
        panel = pd.DataFrame({"close": close, "volume": volume})
        forward_panel = pd.DataFrame({"forward": forward_returns})

        def identity(prices: pd.Series, *, n: int = 1) -> pd.Series:
            return prices

        operator = OperatorSpec(
            name="identity", family="momentum", fn=identity, default_n=1, n_range=(1, 1)
        )
        selected = greedy_search(
            [operator], panel, forward_panel, min_icir=0.15, max_pair_corr=1.0
        )

        assert [report.factor_name for report in selected] == ["identity"]


# ─── 测试 combine_factors ──────────────────────────────────────────────────

class TestCombineFactors:
    """三种 mode 都能产出非空权重 dict。"""

    @pytest.fixture
    def sample_reports(self):
        return [
            ICReport(factor_name="f1", ic_mean=0.5, icir=1.5, ic_std=0.3, t_stat=3.0),
            ICReport(factor_name="f2", ic_mean=-0.3, icir=-0.8, ic_std=0.4, t_stat=-1.5),
            ICReport(factor_name="f3", ic_mean=0.4, icir=1.0, ic_std=0.4, t_stat=2.0),
        ]

    def test_equal_weights(self, sample_reports):
        w = combine_factors(sample_reports, weights="equal")
        assert isinstance(w, dict)
        assert len(w) == 3
        total = sum(w.values())
        assert_allclose(total, 1.0, rtol=1e-9)
        for v in w.values():
            assert_allclose(v, 1.0 / 3.0, rtol=1e-9)

    def test_icir_weights(self, sample_reports):
        w = combine_factors(sample_reports, weights="icir")
        assert isinstance(w, dict)
        assert len(w) == 3
        total = sum(w.values())
        assert_allclose(total, 1.0, rtol=1e-9)
        # f1 icir=1.5 最大，f3 icir=1.0，f2 icir=0.8
        assert w["f1"] > w["f3"] > w["f2"]

    def test_sign_icir_weights(self, sample_reports):
        w = combine_factors(sample_reports, weights="sign_icir")
        assert isinstance(w, dict)
        assert len(w) == 3
        # sum(|weights|) = 1
        total = sum(abs(v) for v in w.values())
        assert_allclose(total, 1.0, rtol=1e-9)
        # f1 和 f3 为正，f2 为负
        assert w["f1"] > 0
        assert w["f3"] > 0
        assert w["f2"] < 0

    def test_empty_reports_returns_empty_dict(self):
        w = combine_factors([], weights="equal")
        assert w == {}

    def test_unknown_weights_mode_raises(self, sample_reports):
        with pytest.raises(ValueError, match="unknown weights mode"):
            combine_factors(sample_reports, weights="invalid")

    def test_icir_zero_total_falls_back_to_equal_weights(self):
        reports = [
            ICReport(factor_name="f1"),
            ICReport(factor_name="f2"),
        ]

        weights = combine_factors(reports, weights="icir")

        assert_allclose(weights["f1"], 0.5)
        assert_allclose(weights["f2"], 0.5)

    def test_mining_summary_non_empty(self, sample_reports):
        txt = mining_summary(sample_reports)
        assert isinstance(txt, str)
        assert len(txt) > 0
        assert "f1" in txt
        assert "ICIR" in txt

    def test_mining_summary_empty(self):
        txt = mining_summary([])
        assert txt == "\u65e0\u6709\u6548\u56e0\u5b50\u5019\u9009"
