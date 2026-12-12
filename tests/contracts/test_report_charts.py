"""M2 可视化报告测试：图表引擎 + HTML/Markdown 集成。

覆盖：
  - report_charts 四大图表生成（SVG + PNG）
  - HTML 报告图表嵌入（SVG base64 img）
  - Markdown 报告图表嵌入（PNG base64 img）
  - generate_html / generate_markdown / generate_pdf 接口
  - enable_chart 参数
  - CLI --no-chart
  - 性能基准
"""
from __future__ import annotations

import time

import pytest

# 导入被测模块（即使 matplotlib 未装也能测试结构）
from quant.backtest.report import (
    _extract_chart_data,
    generate_html,
    generate_markdown,
    generate_pdf,
)
from quant.backtest.report_charts import (
    _THEME,
    _cumsum,
    chart_cumulative_attribution,
    chart_return_timeline,
    chart_waterfall_attribution,
    chart_weight_comparison,
)

# ── 样本数据 ────────────────────────────────────────────────────────────────

def _sample_attr():
    return {
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "per_day": [
            {"date": f"2024-01-{d:02d}",
             "allocation": 0.001 * (d % 5 - 2),
             "selection": 0.002 * (d % 3 - 1),
             "interaction": 0.0005 * (d % 4 - 2),
             "active_return": 0.003 * (d % 5 - 1)}
            for d in range(1, 31)
        ],
        "cumulative": {
            "portfolio_return": 0.15,
            "benchmark_return": 0.10,
            "allocation": 0.03,
            "selection": 0.02,
            "interaction": -0.005,
            "active": 0.045,
        },
        "sector_summary": {
            "银行": {"allocation": 0.01, "selection": 0.02,
                     "interaction": -0.002, "total": 0.028, "avg_weight": 0.20},
            "医药": {"allocation": 0.005, "selection": 0.015,
                     "interaction": 0.001, "total": 0.021, "avg_weight": 0.15},
            "科技": {"allocation": -0.003, "selection": 0.008,
                     "interaction": -0.001, "total": 0.004, "avg_weight": 0.12},
        },
        "info_ratio": 0.85,
        "tracking_error": 0.06,
    }


# ── 图表引擎 ────────────────────────────────────────────────────────────────


class TestCharts:
    def test_cumsum(self):
        assert _cumsum([1, 2, 3]) == [1, 3, 6]
        assert _cumsum([]) == []
        assert _cumsum([0.5]) == [0.5]

    def test_theme_colors(self):
        assert _THEME["primary"] == "#2a3580"
        assert len(_THEME["palette"]) >= 10

    def test_chart_cumulative_svg(self):
        """累计归因图 SVG 生成。"""
        svg = chart_cumulative_attribution(
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            [0.01, 0.02, 0.03],
            [0.01, 0.02, 0.03],
            [0.005, 0.01, 0.015],
            output_format="svg",
        )
        assert svg.startswith(b"<svg") or len(svg) > 0

    def test_chart_cumulative_png(self):
        """累计归因图 PNG 生成。"""
        png = chart_cumulative_attribution(
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            [0.01, 0.02, 0.03],
            [0.01, 0.02, 0.03],
            [0.005, 0.01, 0.015],
            output_format="png",
        )
        assert len(png) > 100

    def test_chart_waterfall(self):
        """瀑布图生成。"""
        wf = chart_waterfall_attribution(
            ["银行", "医药", "科技"],
            [0.01, 0.005, -0.003],
            [0.02, 0.015, 0.008],
            [-0.002, 0.001, -0.001],
            output_format="svg",
        )
        assert len(wf) > 0

    def test_chart_return_timeline(self):
        """收益时序图生成。"""
        rt = chart_return_timeline(
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            [0.0, 0.01, 0.02],
            [0.0, 0.005, 0.015],
            [0.0, 0.005, 0.005],
            output_format="svg",
        )
        assert len(rt) > 0

    def test_chart_weight_comparison(self):
        """权重对比图生成。"""
        wc = chart_weight_comparison(
            ["银行", "医药", "科技"],
            [0.20, 0.15, 0.12],
            [0.18, 0.12, 0.10],
            output_format="svg",
        )
        assert len(wc) > 0

    def test_chart_empty_data_returns_empty(self):
        """空数据应返回空 bytes。"""
        svg = chart_cumulative_attribution([], [], [], [], output_format="svg")
        assert svg == b""

    def test_chart_short_data_returns_empty(self):
        """单日数据应返回空 bytes（不足画图）。"""
        svg = chart_cumulative_attribution(
            ["2024-01-01"], [0.01], [0.02], [0.003], output_format="svg",
        )
        assert svg == b""


# ── HTML 报告 ───────────────────────────────────────────────────────────────


class TestHtmlReport:
    def test_html_has_svg_img_tag(self):
        """matplotlib 可用时，HTML 应含 base64 SVG img。"""
        attr = _sample_attr()
        html = generate_html(attr)
        assert "<img" in html
        assert "svg" in html or "svg+xml" in html  # SVG base64 img

    def test_html_sector_waterfall(self):
        """有行业时，HTML 应有行业图。"""
        attr = _sample_attr()
        html = generate_html(attr)
        # 行业归因瀑布图或权重对比图
        assert "银行" in html or "行业" in html

    def test_html_no_chart_disabled(self):
        """enable_chart=False 时不生成图表。"""
        attr = _sample_attr()
        html = generate_html(attr, enable_chart=False)
        assert "<img" not in html
        assert "svg" not in html

    def test_html_xss_safe(self):
        """XSS payload 在 HTML 中被转义。"""
        attr = _sample_attr()
        attr["start_date"] = "<script>alert(1)</script>"
        html = generate_html(attr)
        assert "<script>" not in html
        assert "&lt;script&gt;" in html or "<script>" not in html

    def test_html_structure(self):
        """HTML 含必要结构。"""
        attr = _sample_attr()
        html = generate_html(attr)
        assert "Brinson" in html
        assert "报告" in html
        assert "组合" in html or "portfolio" in html.lower()

    def test_html_risk_metrics(self):
        """风险指标在 HTML 中。"""
        attr = _sample_attr()
        html = generate_html(attr)
        assert "信息比率" in html or "IR" in html
        assert "跟踪误差" in html or "tracking" in html.lower()


# ── Markdown 报告 ────────────────────────────────────────────────────────────


class TestMarkdownReport:
    def test_md_basic(self):
        """Markdown 生成基础内容。"""
        attr = _sample_attr()
        md = generate_markdown(attr)
        assert "Brinson" in md
        assert "累计" in md or "收益" in md

    def test_md_chart_disabled(self):
        """enable_chart=False 时无图表。"""
        attr = _sample_attr()
        md = generate_markdown(attr, enable_chart=False)
        assert "![png]" not in md.lower() and "data:image/png" not in md

    def test_md_safe_text(self):
        """危险字符被过滤。"""
        attr = _sample_attr()
        md = generate_markdown(attr)
        assert "<script>" not in md
        assert "alert" not in md

    def test_md_chinese_kept(self):
        """中文字符保留。"""
        attr = _sample_attr()
        md = generate_markdown(attr)
        assert "银行" in md
        assert "医药" in md
        assert "科技" in md


# ── PDF 报告 ────────────────────────────────────────────────────────────────


class TestPdfReport:
    def test_pdf_returns_bytes(self):
        """generate_pdf 返回 bytes（weasyprint/reportlab 可用时）。"""
        attr = _sample_attr()
        try:
            pdf = generate_pdf(attr, enable_chart=False)
            assert isinstance(pdf, bytes)
            assert len(pdf) > 0
            assert pdf[:4] == b"%PDF"
        except (ImportError, OSError):
            # weasyprint/libgobject 不可用时跳过
            pytest.skip("weasyprint 或 libgobject 不可用")

    def test_pdf_no_chart(self):
        """enable_chart=False 生成 PDF（不崩溃）。"""
        attr = _sample_attr()
        try:
            pdf = generate_pdf(attr, enable_chart=False)
            assert isinstance(pdf, bytes)
        except (ImportError, OSError):
            pytest.skip("weasyprint 或 libgobject 不可用")


# ── 图表数据提取 ────────────────────────────────────────────────────────────


class TestChartDataExtraction:
    def test_extract_dates(self):
        attr = _sample_attr()
        data = _extract_chart_data(attr)
        assert len(data["dates"]) == 30
        assert data["dates"][0] == "2024-01-01"

    def test_extract_sectors_sorted(self):
        attr = _sample_attr()
        data = _extract_chart_data(attr)
        # 行业按总贡献绝对值降序
        assert data["sectors"][0] == "银行"  # 0.028 最大
        assert len(data["sectors"]) == 3

    def test_extract_empty_sectors(self):
        attr = {"per_day": [{"date": "2024-01-01", "allocation": 0.01,
                              "selection": 0.01, "interaction": 0,
                              "active_return": 0.02}],
                "cumulative": {}}
        data = _extract_chart_data(attr)
        assert data["sectors"] == []

    def test_extract_runs_without_error(self):
        """大数据不崩溃（100 行业 + 1000 天）。"""
        sectors = {f"行业{i}": {"allocation": 0.001, "selection": 0.001,
                                "interaction": 0, "total": 0.002, "avg_weight": 0.01}
                   for i in range(100)}
        per_day = [{"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
                     "allocation": 0.0001, "selection": 0.0001,
                     "interaction": 0, "active_return": 0.0002}
                    for i in range(1000)]
        attr = {"per_day": per_day, "sector_summary": sectors,
                "cumulative": {}}
        data = _extract_chart_data(attr)
        assert len(data["sectors"]) == 15  # 最多 15
        assert len(data["dates"]) == 1000


# ── 性能基准 ────────────────────────────────────────────────────────────────


class TestLargeData:
    def test_extract_chart_data_under_10ms(self):
        """_extract_chart_data（100 行业 + 1000 天）< 10ms。"""
        sectors = {f"行业{i}": {"allocation": 0.001, "selection": 0.001,
                                "interaction": 0, "total": 0.002, "avg_weight": 0.01}
                   for i in range(100)}
        per_day = [{"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
                     "allocation": 0.0001, "selection": 0.0001,
                     "interaction": 0, "active_return": 0.0002}
                    for i in range(1000)]
        attr = {"per_day": per_day, "sector_summary": sectors,
                "cumulative": {}}
        t0 = time.perf_counter()
        for _ in range(10):
            _extract_chart_data(attr)
        elapsed = (time.perf_counter() - t0) / 10
        assert elapsed < 0.01, f"_extract_chart_data took {elapsed*1000:.1f}ms"

    def test_generate_html_with_charts_large_data(self):
        """Chart-enabled HTML remains complete for 100 sectors and 1,000 days."""
        sectors = {f"行业{i}": {"allocation": 0.001, "selection": 0.001,
                                "interaction": 0, "total": 0.002, "avg_weight": 0.01}
                   for i in range(100)}
        per_day = [{"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
                     "allocation": 0.0001, "selection": 0.0001,
                     "interaction": 0, "active_return": 0.0002}
                    for i in range(1000)]
        attr = {"per_day": per_day, "sector_summary": sectors,
                "cumulative": {},
                "start_date": "2024-01-01", "end_date": "2024-12-31"}
        html = generate_html(attr, enable_chart=True)
        assert len(html) > 1000
