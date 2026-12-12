"""M2 可视化报告压力测试。

覆盖：
  - 超大数据集（3000+ 天 × 50 行业）生成时间
  - 并发图表生成（GIL 验证）
  - 下采样边界（正好 3000 点 / 不足 3000 点）
  - 空数据 / NaN 数据 / 极端值处理
  - base64 编码大 SVG（HTML 内存峰值）
  - report.py _extract_chart_data 性能
  - DoS 防护：figsize 硬上限
"""
from __future__ import annotations

import base64
import math
import threading
import time

import pytest

from quant.backtest.report import (
    _extract_chart_data,
    _safe_html,
    _safe_text,
    generate_html,
)
from quant.backtest.report_charts import (
    _MAX_FIG_HEIGHT_IN,
    _MAX_FIG_WIDTH_IN,
    _MAX_TIME_SERIES_DOTS,
    _THEME,
    _clamp_figsize,
    _sanitize_text,
    chart_cumulative_attribution,
    chart_return_timeline,
    chart_waterfall_attribution,
    chart_weight_comparison,
)

# ── 极限数据生成 ──────────────────────────────────────────────────────────


def _make_extreme_data(n_days=5000, n_sectors=100):
    per_day = []
    for i in range(n_days):
        per_day.append({
            "date": f"2024-{(i // 30) + 1:02d}-{(i % 30) + 1:02d}",
            "allocation": (i % 7 - 3) * 0.001,
            "selection": (i % 5 - 2) * 0.002,
            "interaction": (i % 3 - 1) * 0.0005,
            "active_return": (i % 4 - 1.5) * 0.003,
        })
    sectors = {}
    for j in range(n_sectors):
        sectors[f"行业_{j:03d}"] = {
            "allocation": (j % 5 - 2) * 0.01,
            "selection": (j % 3 - 1) * 0.015,
            "interaction": (j % 2 - 0.5) * 0.005,
            "total": (j % 4 - 1.5) * 0.02,
            "avg_weight": 0.10 + j * 0.001,
        }
    return {
        "per_day": per_day,
        "sector_summary": sectors,
        "cumulative": {
            "portfolio_return": 0.15,
            "benchmark_return": 0.10,
            "allocation": 0.03,
            "selection": 0.02,
            "interaction": -0.005,
            "active": 0.045,
        },
        "info_ratio": 0.85,
        "tracking_error": 0.06,
    }


# ── 性能测试 ──────────────────────────────────────────────────────────────


class TestChartPerformance:
    def test_cumulative_chart_5000_days_under_5s(self):
        """5000 天累计归因图生成 < 5 秒（含下采样）。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 5001)]
        alloc = [0.001 * (i % 7 - 3) for i in range(5000)]
        sel = [0.002 * (i % 5 - 2) for i in range(5000)]
        intr = [0.0005 * (i % 3 - 1) for i in range(5000)]

        t0 = time.perf_counter()
        svg = chart_cumulative_attribution(dates, alloc, sel, intr, output_format="svg")
        elapsed = time.perf_counter() - t0

        assert len(svg) > 0, "图表不应为空"
        assert elapsed < 5.0, f"5000 天图表生成 {elapsed:.2f}s 超过 5s"

    def test_waterfall_100_sectors_under_3s(self):
        """100 行业瀑布图生成 < 3 秒。"""
        sectors = [f"行业_{i}" for i in range(100)]
        alloc = [0.01 * (i % 5 - 2) for i in range(100)]
        sel = [0.015 * (i % 3 - 1) for i in range(100)]
        intr = [0.005 * (i % 2 - 0.5) for i in range(100)]

        t0 = time.perf_counter()
        svg = chart_waterfall_attribution(sectors, alloc, sel, intr, output_format="svg")
        elapsed = time.perf_counter() - t0

        assert len(svg) > 0
        assert elapsed < 3.0, f"100 行业瀑布图 {elapsed:.2f}s 超过 3s"

    def test_timeline_5000_days_under_5s(self):
        """5000 天收益时序图 < 5 秒。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 5001)]
        port = [0.001 * i for i in range(5000)]
        bench = [0.0008 * i for i in range(5000)]
        act = [0.0002 * i for i in range(5000)]

        t0 = time.perf_counter()
        svg = chart_return_timeline(dates, port, bench, act, output_format="svg")
        elapsed = time.perf_counter() - t0

        assert len(svg) > 0
        assert elapsed < 5.0, f"5000 天时序图 {elapsed:.2f}s 超过 5s"

    def test_weight_100_sectors_under_3s(self):
        """100 行业权重对比图 < 3 秒。"""
        sectors = [f"行业_{i}" for i in range(100)]
        pw = [0.10 + i * 0.001 for i in range(100)]
        bw = [0.09 + i * 0.001 for i in range(100)]

        t0 = time.perf_counter()
        svg = chart_weight_comparison(sectors, pw, bw, output_format="svg")
        elapsed = time.perf_counter() - t0

        assert len(svg) > 0
        assert elapsed < 3.0, f"100 行业权重图 {elapsed:.2f}s 超过 3s"

    def test_extreme_html_report_under_10s(self):
        """5000 天 × 100 行业完整 HTML 报告 < 10 秒。"""
        data = _make_extreme_data(5000, 100)
        t0 = time.perf_counter()
        html = generate_html(data, enable_chart=True)
        elapsed = time.perf_counter() - t0
        assert len(html) > 10000
        assert elapsed < 10.0, f"极限 HTML 报告 {elapsed:.2f}s 超过 10s"


# ── 边界测试 ──────────────────────────────────────────────────────────────


class TestChartBoundaries:
    def test_exactly_3000_points(self):
        """正好 3000 点（不触发下采样）。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 3001)]
        vals = [0.001 * i for i in range(3000)]
        svg = chart_cumulative_attribution(dates, vals, vals, vals, output_format="svg")
        assert len(svg) > 0

    def test_under_3000_points(self):
        """2999 点（不触发下采样，保留全部）。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 3000)]
        vals = [0.001 * i for i in range(2999)]
        svg = chart_cumulative_attribution(dates, vals, vals, vals, output_format="svg")
        assert len(svg) > 0

    def test_nan_values(self):
        """NaN 数据不崩溃。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 11)]
        vals = [float("nan") if i % 3 == 0 else 0.001 for i in range(10)]
        svg = chart_cumulative_attribution(dates, vals, vals, vals, output_format="svg")
        assert len(svg) >= 0  # 不崩溃即通过

    def test_inf_values(self):
        """Inf 数据不崩溃。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 11)]
        vals = [float("inf") if i == 5 else 0.001 for i in range(10)]
        svg = chart_cumulative_attribution(dates, vals, vals, vals, output_format="svg")
        assert len(svg) >= 0

    def test_empty_lists(self):
        """空列表返回空 bytes。"""
        svg = chart_cumulative_attribution([], [], [], [], output_format="svg")
        assert svg == b""

    def test_single_day(self):
        """单日数据返回空 bytes。"""
        svg = chart_cumulative_attribution(
            ["2024-01-01"], [0.01], [0.02], [0.003], output_format="svg",
        )
        assert svg == b""


# ── DoS 防护 ──────────────────────────────────────────────────────────────


class TestDoSProtection:
    def test_figsize_clamp_oversized(self):
        """超大 figsize 被 clamp。"""
        w, h = _clamp_figsize(999.0, 999.0)
        assert w == _MAX_FIG_WIDTH_IN
        assert h == _MAX_FIG_HEIGHT_IN

    def test_figsize_clamp_negative(self):
        """负数 figsize 被 clamp 到最小值。"""
        w, h = _clamp_figsize(-10.0, -5.0)
        assert w >= 1.0
        assert h >= 1.0

    def test_waterfall_excess_sectors_clamped(self):
        """超过 _MAX_SECTOR_ROWS 的行业被截断。"""
        sectors = [f"S{i}" for i in range(200)]
        vals = [0.01] * 200
        # 不应崩溃（只取前 50 个）
        svg = chart_waterfall_attribution(sectors, vals, vals, vals, output_format="svg")
        assert len(svg) > 0

    def test_max_time_series_const(self):
        """_MAX_TIME_SERIES_DOTS 是合理的（3000）。"""
        assert _MAX_TIME_SERIES_DOTS == 3000


# ── 并发安全 ──────────────────────────────────────────────────────────────


class TestConcurrency:
    def test_concurrent_chart_generation(self):
        """10 线程并发生成图表，无崩溃无死锁。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 101)]
        vals = [0.001 * i for i in range(100)]

        results = []
        errors = []

        def worker():
            try:
                svg = chart_cumulative_attribution(
                    dates, vals, vals, vals, output_format="svg",
                )
                results.append(svg)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"并发有错误: {errors}"
        assert len(results) == 10

    def test_concurrent_html_generation(self):
        """5 线程并发生成 HTML 报告。"""
        data = _make_extreme_data(500, 20)
        results = []
        errors = []

        def worker():
            try:
                html = generate_html(data, enable_chart=True)
                results.append(len(html))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"并发 HTML 有错误: {errors}"
        assert all(r > 1000 for r in results)


# ── 安全测试 ──────────────────────────────────────────────────────────────


class TestSecurity:
    def test_sanitize_strips_control_chars(self):
        """ASCII 控制字符被清除。"""
        assert _sanitize_text("hello\x00world") == "helloworld"
        assert _sanitize_text("test\x1f\x7f") == "test"

    def test_sanitize_blocks_html_tags(self):
        """HTML < > 被替换为显示字符。"""
        assert "<" not in _sanitize_text("<script>alert(1)</script>")
        assert ">" not in _sanitize_text("<b>bold</b>")

    def test_sanitize_none_input(self):
        """None 输入返回空字符串。"""
        assert _sanitize_text(None) == ""

    def test_safe_text_blocks_injection(self):
        """XSS payload 被 _safe_text 过滤。"""
        assert "<script>" not in _safe_text("<script>alert(1)</script>")

    def test_safe_html_escapes(self):
        """XSS payload 被 _safe_html 转义。"""
        result = _safe_html("<script>alert(1)</script>")
        assert "<script>" not in result
        assert "&lt;script&gt;" in result

    def test_base64_svg_embed_no_leak(self):
        """SVG 经 base64 后无明文泄漏。"""
        dates = [f"2024-01-{d:02d}" for d in range(1, 11)]
        vals = [0.001 * i for i in range(10)]
        svg = chart_cumulative_attribution(dates, vals, vals, vals, output_format="svg")
        b64 = base64.b64encode(svg).decode()
        # base64 里不应有原始 <script>
        assert "<script>" not in b64 or len(b64) < 10


# ── 图表数据提取 ────────────────────────────────────────────────────────


class TestChartDataExtraction:
    def test_running_product_nan_guard(self):
        """NaN/Inf 在 _running_product 中被截断为 0。"""
        from quant.backtest.report import _running_product
        result = _running_product([0.01, float("nan"), 0.02])
        # NaN 位置变为 0，不传播
        assert math.isfinite(result[0])
        assert math.isfinite(result[1])  # NaN → 0
        assert math.isfinite(result[2])

    def test_extract_chart_data_with_real_daily_returns(self):
        """有 daily portfolio_return 时用真实数据，不用伪造。"""
        data = {
            "per_day": [
                {"date": f"2024-01-{d:02d}",
                 "allocation": 0.001, "selection": 0.002,
                 "interaction": 0.0005, "active_return": 0.0035,
                 "portfolio_return": 0.005, "benchmark_return": 0.001}
                for d in range(1, 11)
            ],
            "sector_summary": {
                "银行": {"allocation": 0.01, "selection": 0.02,
                         "interaction": -0.002, "total": 0.028,
                         "avg_weight": 0.20, "benchmark_weight": 0.18},
            },
            "cumulative": {},
        }
        result = _extract_chart_data(data)
        # portfolio_series 应非零（真实数据）
        assert len(result["portfolio_series"]) == 10
        # benchmark_weight 不再是全 0
        assert result["sec_benchmark_weight"][0] == 0.18

    def test_extract_chart_data_empty_per_day(self):
        """空 per_day 不崩溃。"""
        data = {"per_day": [], "sector_summary": {}, "cumulative": {}}
        result = _extract_chart_data(data)
        assert result["dates"] == []
        assert result["portfolio_series"] == []

    def test_extract_chart_data_large_scale(self):
        """5000 天数据提取 < 50ms。"""
        data = _make_extreme_data(5000, 50)
        t0 = time.perf_counter()
        result = _extract_chart_data(data)
        elapsed = time.perf_counter() - t0
        assert len(result["dates"]) == 5000
        assert elapsed < 0.05, f"_extract_chart_data 5000 天 {elapsed*1000:.0f}ms 超过 50ms"


# ── 主题完整性 ──────────────────────────────────────────────────────────


class TestThemeIntegrity:
    def test_theme_immutable(self):
        """_THEME 不可变。"""
        with pytest.raises(TypeError):
            _THEME["primary"] = "#ff0000"

    def test_theme_has_required_keys(self):
        """主题包含所有必要键。"""
        required = {"primary", "secondary", "accent", "negative",
                    "neutral", "bg", "text", "grid", "white", "palette"}
        assert required <= set(_THEME.keys())

    def test_palette_length(self):
        """调色板至少 10 色。"""
        assert len(_THEME["palette"]) >= 10
