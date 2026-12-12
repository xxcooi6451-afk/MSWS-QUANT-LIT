"""W6 多因子归因集成测试。

覆盖：
  1. MultiFactorAttributionPipeline 本地 fallback 合成数据跑通
  2. summary() 返回 dict 含 keys: cumulative_alpha / top_factors / coverage / n_days
  3. render_mfa_dashboard 产出 3 个文件，全部非空
  4. render_mfa_html 产出 HTML >1KB，含"因子归因"字样
  5. Carino Smoother 守恒验证：Σ_smoothed = Σ_active（误差 < 1e-9）
  6. 端到端：构造已知 β=0.5 模型，回归估计 β 误差 < 0.05
  7. Alpha = 0 时，cumulative_alpha == 0
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest

from quant.backtest.mfa_report import render_mfa_html
from quant.backtest.mfa_visualizer import render_mfa_dashboard
from quant.backtest.multi_factor_attribution import (
    CarinoSmoother,
)
from quant.backtest.multi_factor_engine import (
    MultiFactorAttributionPipeline,
    _synthetic_factor_returns,
    synthetic_portfolio_returns,
)
from quant.backtest.multi_factor_model import (
    FactorReturns,
    MultiFactorAttributionResult,
)

# ════════════════════════════════════════════════════════════════════════════
# 1. Carino Smoother 守恒验证
# ════════════════════════════════════════════════════════════════════════════


class TestCarinoConservation:
    """Carino Smoother 保证 Σ_smoothed = Σ_active（误差 < 1e-9）。"""

    def test_carino_exact_sum(self):
        """无 alpha 时：平滑前后因子累计之和 = active 累计之和。"""
        np.random.seed(42)
        T, k = 100, 4
        fc = np.random.randn(T, k) * 0.01  # 每日因子贡献
        active = np.random.randn(T) * 0.01  # 每日超额

        smoothed = CarinoSmoother.smooth(fc, active)

        sum_smoothed = float(smoothed.sum())
        sum_active = float(active.sum())
        assert abs(sum_smoothed - sum_active) < 1e-9, (
            f"Carino 守恒失败：|{sum_smoothed:.15f} - {sum_active:.15f}| = "
            f"{abs(sum_smoothed - sum_active):.2e} >= 1e-9"
        )

    def test_carino_zero_active(self):
        """全零 active → 平滑不改变。"""
        T, k = 50, 3
        fc = np.random.randn(T, k) * 0.01
        active = np.zeros(T)

        smoothed = CarinoSmoother.smooth(fc, active)
        np.testing.assert_allclose(smoothed, fc, atol=1e-14)

    def test_carino_all_zero_factor(self):
        """全零因子贡献 → 平滑不改变。"""
        T, k = 30, 2
        fc = np.zeros((T, k))
        active = np.random.randn(T) * 0.01

        smoothed = CarinoSmoother.smooth(fc, active)
        np.testing.assert_allclose(smoothed, fc, atol=1e-14)

    def test_carino_large_alpha(self):
        """强 alpha（active vs 因子贡献差异大）→ 守恒仍成立。"""
        T, k = 60, 5
        # active = 因子之和 + 强 alpha
        alpha_vec = 0.05
        fc = np.random.randn(T, k) * 0.005
        active = fc.sum(axis=1) + alpha_vec

        smoothed = CarinoSmoother.smooth(fc, active)
        sum_smoothed = float(smoothed.sum())
        sum_active = float(active.sum())
        assert abs(sum_smoothed - sum_active) < 1e-9

    def test_carino_negative_total(self):
        """active 总和为负 → 守恒仍成立。"""
        T, k = 40, 3
        fc = np.random.randn(T, k) * 0.01
        active = -np.abs(np.random.randn(T) * 0.01)

        smoothed = CarinoSmoother.smooth(fc, active)
        sum_smoothed = float(smoothed.sum())
        sum_active = float(active.sum())
        assert abs(sum_smoothed - sum_active) < 1e-9

    def test_carino_verify_sum_dict(self):
        """verify_sum 辅助函数正确。"""
        T, k = 80, 4
        fc = np.random.randn(T, k) * 0.008
        active = np.random.randn(T) * 0.008

        result = CarinoSmoother.verify_sum(fc, active)
        assert abs(result["sum_diff_smoothed_active"]) < 1e-9


# ════════════════════════════════════════════════════════════════════════════
# 2. 合成数据生成器
# ════════════════════════════════════════════════════════════════════════════


class TestSyntheticData:
    """合成因子 + 组合超额数据生成器。"""

    def test_synthetic_factor_returns_shape(self):
        """合成因子维度：dates × factors。"""
        fr = _synthetic_factor_returns(
            "2024-01-01", "2024-12-31", factor_names=["market", "size", "value"]
        )
        assert len(fr.dates) > 100  # 约 240 交易日
        assert len(fr.values[0]) == 3
        assert fr.factor_names == ("market", "size", "value")

    def test_synthetic_dates_strictly_increasing(self):
        """日期严格升序。"""
        fr = _synthetic_factor_returns("2024-01-01", "2024-03-31")
        for i in range(len(fr.dates) - 1):
            assert fr.dates[i] < fr.dates[i + 1]

    def test_synthetic_portfolio_returns_shape(self):
        """synthetic_portfolio_returns 输出维度对齐。"""
        pr, br, fr = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            seed=42,
        )
        assert set(pr.keys()) == set(br.keys())
        assert fr.factor_names == ("market", "size", "value")
        assert len(pr) == len(fr.dates)

    def test_synthetic_with_known_beta(self):
        """已知 β 时，synthetic 数据生成正确（无噪声）。"""
        beta_true = {"market": 0.5, "size": 0.3, "value": 0.2}
        pr, br, fr = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            beta_true=beta_true,
            alpha=0.0,
            noise_std=0.0,  # 无噪声
            seed=42,
        )
        # 无噪声时：r_active = Σ β × r_f
        for ds, row in zip(fr.dates, fr.values, strict=False):
            expected = sum(
                beta_true[f] * r for f, r in zip(fr.factor_names, row, strict=False)
            )
            assert abs(pr[ds] - expected) < 1e-10


# ════════════════════════════════════════════════════════════════════════════
# 3. Pipeline 在本地 fallback 模式下跑通合成数据
# ════════════════════════════════════════════════════════════════════════════


class TestPipelineLocalFallback:
    """MultiFactorAttributionPipeline 纯本地 fallback。"""

    def test_pipeline_runs_with_synthetic(self):
        """Pipeline 使用合成因子完成计算。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value", "momentum", "quality"],
            beta_true={
                "market": 0.5,
                "size": 0.3,
                "value": 0.1,
                "momentum": 0.05,
                "quality": 0.05,
            },
            alpha=0.001,
            seed=42,
        )

        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
            synthetic_fallback=True,
            use_carino=True,
        )
        result = pipe.compute(pr, br)

        assert result is not None
        assert result.n_days > 100
        assert set(result.factor_names) <= {"market", "size", "value"}
        assert result.cumulative_total_active != 0.0 or result.n_days > 0

    def test_pipeline_without_benchmark(self):
        """benchmark_returns=None 时退化为基准=0。"""
        pr, _, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-06-30",
            factor_names=["market", "size"],
            seed=123,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],
            start="2024-01-01",
            end="2024-06-30",
        )
        result = pipe.compute(pr, benchmark_returns=None)

        assert result is not None
        assert len(result.daily_active_returns) > 0

    def test_pipeline_rolling_window(self):
        """rolling_window 参数生效。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],
            start="2024-01-01",
            end="2024-12-31",
            rolling_window=60,
        )
        result = pipe.compute(pr, br)
        assert result is not None

    def test_pipeline_invalid_factor_raises(self):
        """请求不在 FactorReturns 中的因子 → ValueError。

        策略：注入仅含 'market' 的因子收益，然后请求 'nonexistent'，
        pipeline 会发现该因子不在可用列表中。
        """
        # 先获取一个合法的 FactorReturns
        fr_market = _synthetic_factor_returns(
            "2024-01-01",
            "2024-03-31",
            factor_names=["market"],
        )
        # 构造仅含 market 的 portfolio_returns
        pr = {}
        br = {}
        for ds, row in zip(fr_market.dates, fr_market.values, strict=False):
            pr[ds] = float(sum(row))
            br[ds] = 0.0

        pipe = MultiFactorAttributionPipeline(
            factor_names=["nonexistent"],
            start="2024-01-01",
            end="2024-03-31",
        )
        with pytest.raises(ValueError, match="因子.*不在"):
            pipe.compute(pr, br, factor_returns=fr_market)


# ════════════════════════════════════════════════════════════════════════════
# 4. summary() 返回 dict 含所需 keys
# ════════════════════════════════════════════════════════════════════════════


class TestSummaryDict:
    """summary() 返回 dict 含 cumulative_alpha / top_factors / coverage / n_days。"""

    REQUIRED_KEYS = {
        "cumulative_alpha",
        "top_factors",
        "coverage",
        "n_days",
        "start_date",
        "end_date",
        "factor_count",
        "total_active",
        "factor_total",
        "interpretation",
    }

    def test_summary_has_required_keys(self):
        """summary() 包含所有必需字段。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
        )
        pipe.compute(pr, br)
        summary = pipe.summary()

        assert isinstance(summary, dict)
        missing = self.REQUIRED_KEYS - set(summary.keys())
        assert not missing, f"缺少字段: {missing}"

    def test_summary_top_factors_structure(self):
        """top_factors 是列表，每个元素含 name/contribution/pct。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],
            start="2024-01-01",
            end="2024-12-31",
        )
        pipe.compute(pr, br)
        summary = pipe.summary()

        assert isinstance(summary["top_factors"], list)
        for tf in summary["top_factors"]:
            assert set(tf.keys()) == {"name", "contribution", "pct"}

    def test_summary_before_compute_raises(self):
        """未调用 compute() 时 summary() 抛出 RuntimeError。"""
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"],
            start="2024-01-01",
            end="2024-03-31",
        )
        with pytest.raises(RuntimeError, match="先调用 compute"):
            pipe.summary()

    def test_summary_coverage_range(self):
        """coverage 在 [0, 1] 范围内。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value", "momentum", "quality"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
        )
        pipe.compute(pr, br)
        summary = pipe.summary()
        assert 0.0 <= summary["coverage"] <= 1.0


# ════════════════════════════════════════════════════════════════════════════
# 5. render_mfa_dashboard 产出 3 个文件，全部非空
# ════════════════════════════════════════════════════════════════════════════


class TestMfaVisualizer:
    """render_mfa_dashboard 输出 3 个文件。"""

    def test_dashboard_three_files(self):
        """3 个文件全部产出。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = render_mfa_dashboard(result, Path(tmpdir))

            assert "contrib_path" in paths
            assert "cumulative_path" in paths
            assert "summary_path" in paths

            for key in ("contrib_path", "cumulative_path", "summary_path"):
                p = paths[key]
                assert p.exists(), f"{key} 文件不存在"
                size = p.stat().st_size
                assert size > 0, f"{key} 文件为空"

    def test_dashboard_summary_json_valid(self):
        """mfa_summary.json 是合法 JSON。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size"],
            seed=99,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = render_mfa_dashboard(result, Path(tmpdir))
            summary_path = paths["summary_path"]
            with open(summary_path, encoding="utf-8") as f:
                data = json.load(f)

            assert "cumulative_alpha" in data
            assert "factor_names" in data
            assert "coverage" in data


# ════════════════════════════════════════════════════════════════════════════
# 6. render_mfa_html 产出 HTML >1KB，含"因子归因"字样
# ════════════════════════════════════════════════════════════════════════════


class TestMfaHtmlReport:
    """render_mfa_html 输出 HTML 报告。"""

    def test_html_file_size_and_content(self):
        """HTML >1KB 且含"因子归因"。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = render_mfa_html(
                result,
                Path(tmpdir) / "mfa_report",
                title="因子归因报告",
            )
            assert out_path.suffix.lower() == ".html"
            content = out_path.read_text(encoding="utf-8")
            size_kb = len(content) / 1024
            assert size_kb > 1.0, f"HTML 仅 {size_kb:.2f}KB < 1KB"
            assert "因子归因" in content, "HTML 不含'因子归因'字样"

    def test_html_no_extension_added(self):
        """output_path 含 .html 后缀时不再追加。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-06-30",
            factor_names=["market"],
            seed=1,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"],
            start="2024-01-01",
            end="2024-06-30",
        )
        result = pipe.compute(pr, br)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = render_mfa_html(
                result,
                Path(tmpdir) / "report.html",
            )
            assert out_path.name == "report.html"
            assert out_path.exists()

    def test_html_escapes_untrusted_text(self):
        """标题、因子名与数据来源不能作为 HTML 注入。"""
        factor_name = "<img src=x onerror=alert(1)>"
        result = MultiFactorAttributionResult(
            start_date="2024-01-01",
            end_date="2024-01-02",
            factor_names=(factor_name,),
            cumulative_factor_contrib={factor_name: 0.01},
            cumulative_alpha=0.01,
            cumulative_total_active=0.02,
            cumulative_factor_series=((0.01,), (0.02,)),
            daily_active_returns=(0.01, 0.01),
            n_days=2,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = render_mfa_html(
                result,
                Path(tmpdir) / "report.html",
                title="<script>alert('title')</script>",
                factor_data_source="<script>alert('source')</script>",
            )
            content = out_path.read_text(encoding="utf-8")

        assert "<script>alert" not in content
        assert "<img src=x" not in content
        assert "&lt;script&gt;" in content
        assert "&lt;img src=x onerror=alert(1)&gt;" in content


# ════════════════════════════════════════════════════════════════════════════
# 7. 端到端：构造已知 β=0.5 模型，回归估计 β 误差 < 0.05
# ════════════════════════════════════════════════════════════════════════════


class TestEndToEndBetaEstimation:
    """已知 β 模型，验证 OLS 估计准确性。"""

    def test_estimated_beta_error_less_than_005(self):
        """回归估计的 β 与真实 β 误差 < 0.05。

        策略：构造正交因子（各因子收益互不相关），直接注入因子收益，
        使回归能准确识别各因子对应的 β。
        """
        # 真实 β：4 个因子各 0.5
        beta_true = {"f0": 0.5, "f1": 0.5, "f2": 0.5, "f3": 0.5}
        n_days = 242

        # 构造正交因子收益（各因子独立）
        rng = np.random.default_rng(777)
        dates = []
        d = __import__("datetime").date(2024, 1, 1)
        from quant.data.provider import is_trading_day

        while len(dates) < n_days:
            ds = d.isoformat()
            if is_trading_day(ds):
                dates.append(ds)
            d += __import__("datetime").timedelta(days=1)

        values = []
        for _ in range(n_days):
            # 4 个独立因子（缩放到合理收益范围：均值 0，std=0.01，|v| < 1）
            row = tuple(float(rng.standard_normal() * 0.01) for _ in range(4))
            values.append(row)

        fr = FactorReturns(
            dates=tuple(dates),
            values=tuple(values),
            factor_names=("f0", "f1", "f2", "f3"),
        )

        # 构造 r_active = Σ β × r_f（已知模型，无 alpha、无噪声）
        np.random.default_rng(777)
        pr = {}
        br = {}
        for ds, row in zip(fr.dates, fr.values, strict=False):
            r_active = sum(
                beta_true[f] * r for f, r in zip(fr.factor_names, row, strict=False)
            )
            pr[ds] = float(r_active)
            br[ds] = 0.0

        pipe = MultiFactorAttributionPipeline(
            factor_names=["f0", "f1", "f2", "f3"],
            start=dates[0],
            end=dates[-1],
        )
        result = pipe.compute(pr, br, factor_returns=fr)

        assert result.regression is not None
        estimated_betas = dict(
            zip(result.regression.factor_names, result.regression.betas, strict=False)
        )

        for fname, true_beta in beta_true.items():
            est = estimated_betas.get(fname, 0.0)
            error = abs(est - true_beta)
            assert error < 0.05, (
                f"因子 {fname} β 估计误差 {error:.4f} >= 0.05 "
                f"(真实={true_beta}, 估计={est})"
            )

    def test_alpha_zero_cumulative_alpha_zero(self):
        """alpha = 0 时，cumulative_alpha == 0（无残差）。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size"],
            beta_true={"market": 0.5, "size": 0.5},
            alpha=0.0,
            noise_std=0.0,  # 无噪声 → 完美拟合
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)

        # 无噪声 + 全因子覆盖 → 残差应极小
        assert abs(result.cumulative_alpha) < 1e-6, (
            f"无噪声时 cumulative_alpha 应 ≈ 0，实际={result.cumulative_alpha}"
        )

    def test_high_alpha_registers(self):
        """强 alpha（0.005/天）能被回归检测到。

        关键：回归的 alpha 字段捕获常数项，cumulative_alpha = sum(residuals)。
        当回归完美拟合时，residuals → 0，cumulative_alpha → 0。
        所以改为验证 regression.alpha == 0.005（误差 < 0.001）。
        """
        alpha_daily = 0.005

        # 构造零均值正交因子（4 个独立因子，|v| < 1）
        rng = np.random.default_rng(123)
        dates = []
        d = __import__("datetime").date(2024, 1, 1)
        from quant.data.provider import is_trading_day

        n_days = 242
        while len(dates) < n_days:
            ds = d.isoformat()
            if is_trading_day(ds):
                dates.append(ds)
            d += __import__("datetime").timedelta(days=1)

        values = []
        for _ in range(n_days):
            # 4 个独立因子（缩放到合理收益范围，|v| < 1）
            row = tuple(float(rng.standard_normal() * 0.005) for _ in range(4))
            values.append(row)

        fr = FactorReturns(
            dates=tuple(dates),
            values=tuple(values),
            factor_names=("f0", "f1", "f2", "f3"),
        )

        # r_active = 0 + alpha + 0 = constant alpha
        pr = {}
        br = {}
        for ds, _ in zip(fr.dates, fr.values, strict=False):
            pr[ds] = alpha_daily
            br[ds] = 0.0

        pipe = MultiFactorAttributionPipeline(
            factor_names=["f0", "f1", "f2", "f3"],
            start=dates[0],
            end=dates[-1],
        )
        result = pipe.compute(pr, br, factor_returns=fr)

        # 回归 alpha（截距）应捕获常数项
        assert result.regression is not None
        assert abs(result.regression.alpha - alpha_daily) < 0.001, (
            f"Alpha 检测失败：期望 {alpha_daily:.4f}，"
            f"实际 regression.alpha={result.regression.alpha:.6f}"
        )
        # 残差应接近 0（完美拟合）
        assert abs(result.cumulative_alpha) < 0.01, (
            f"残差 alpha 应接近 0，实际={result.cumulative_alpha:.2e}"
        )

    def test_carino_smoothed_vs_raw_comparison(self):
        """Carino 守恒：Σ_all_smoothed_factors = total_active（误差 < 1e-9）。

        Carino 保证：Σ_f Σ_t smoothed_{f,t} = Σ_t active_t
        而非 raw_sum == smoothed_sum（两者通常不相等）。
        """
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            beta_true={"market": 0.4, "size": 0.3, "value": 0.2},
            alpha=0.001,
            noise_std=0.002,
            seed=42,
        )

        # 无 Carino
        pipe_raw = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
            use_carino=False,
        )
        pipe_raw.compute(pr, br)

        # 有 Carino
        pipe_smooth = MultiFactorAttributionPipeline(
            factor_names=["market", "size", "value"],
            start="2024-01-01",
            end="2024-12-31",
            use_carino=True,
        )
        result_smooth = pipe_smooth.compute(pr, br)

        # 验证 Carino 守恒：Σ_f Σ_t smoothed_{f,t} = total_active
        sum_smoothed = sum(result_smooth.cumulative_factor_contrib.values())
        total_active = result_smooth.cumulative_total_active
        assert abs(sum_smoothed - total_active) < 1e-9, (
            f"Carino 守恒失败：sum_smoothed={sum_smoothed:.10f}，"
            f"total_active={total_active:.10f}，差={abs(sum_smoothed - total_active):.2e}"
        )


# ════════════════════════════════════════════════════════════════════════════
# 8. 边界条件
# ════════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """边界条件测试。"""

    def test_single_factor(self):
        """单因子模型。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"],
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)
        assert len(result.factor_names) == 1

    def test_factor_subset_of_available(self):
        """指定因子为可用因子的子集。"""
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value"],
            seed=42,
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market", "size"],  # 仅请求 2/3
            start="2024-01-01",
            end="2024-12-31",
        )
        result = pipe.compute(pr, br)
        assert len(result.factor_names) == 2

    def test_empty_portfolio_returns_raises(self):
        """空 portfolio_returns → ValueError。"""
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"],
            start="2024-01-01",
            end="2024-03-31",
        )
        with pytest.raises(ValueError, match="日期交集过少"):
            pipe.compute({}, {})

    def test_synthetic_factors_all_five(self):
        """5 个合成因子全可用。"""
        fr = _synthetic_factor_returns(
            "2024-01-01",
            "2024-12-31",
            factor_names=["market", "size", "value", "momentum", "quality"],
        )
        assert fr.factor_names == ("market", "size", "value", "momentum", "quality")
        assert len(fr.dates) > 200


class TestFactorDataSource:
    """MFA 结果必须披露因子数据来源。"""

    def test_synthetic_fallback_is_marked(self):
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01", "2024-03-31", factor_names=["market"], seed=42
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"], start="2024-01-01", end="2024-03-31"
        )
        pipe.compute(pr, br)
        assert pipe.factor_data_source == "synthetic"
        assert pipe.summary()["factor_data_source"] == "synthetic"

    def test_injected_factor_returns_are_marked_feed(self):
        fr = _synthetic_factor_returns(
            "2024-01-01", "2024-03-31", factor_names=["market"]
        )
        pr = {d: float(sum(vals)) for d, vals in zip(fr.dates, fr.values, strict=False)}
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"], start="2024-01-01", end="2024-03-31"
        )
        pipe.compute(pr, factor_returns=fr)
        assert pipe.factor_data_source == "feed"
        assert pipe.summary()["factor_data_source"] == "feed"

    def test_artifacts_disclose_factor_data_source(self, tmp_path):
        pr, br, _ = synthetic_portfolio_returns(
            "2024-01-01", "2024-03-31", factor_names=["market"], seed=42
        )
        pipe = MultiFactorAttributionPipeline(
            factor_names=["market"], start="2024-01-01", end="2024-03-31"
        )
        result = pipe.compute(pr, br)
        paths = render_mfa_dashboard(
            result, tmp_path, factor_data_source=pipe.factor_data_source
        )
        summary = json.loads(Path(paths["summary_path"]).read_text(encoding="utf-8"))
        assert summary["factor_data_source"] == "synthetic"
        report = render_mfa_html(
            result, tmp_path / "report", factor_data_source=pipe.factor_data_source
        )
        assert "因子数据来源：synthetic" in report.read_text(encoding="utf-8")
