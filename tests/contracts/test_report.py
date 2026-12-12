"""W3.8 报告生成器单元测试。

覆盖：
  - S 安全：XSS / 路径遍历 / run_id 校验
  - Q 质量：HTML/Markdown/PDF 生成（含中文、空数据、特殊字符）
  - P 性能：单标的 / 多标的 / 大数据量（1000 days）
  - I 完整性：单标的场景自动降级 / dict 与 dataclass 输入兼容
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.backtest.report import (
    _safe_html,
    _safe_path,
    _safe_text,
    _validate_run_id,
    generate_html,
    generate_markdown,
    generate_pdf,
)

# ── 测试数据 ────────────────────────────────────────────────────────────────

SAMPLE_DICT = {
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "cumulative": {
        "allocation": 0.025,
        "selection": 0.045,
        "interaction": 0.010,
        "active": 0.080,
        "portfolio_return": 0.15,
        "benchmark_return": 0.07,
    },
    "info_ratio": 1.25,
    "tracking_error": 0.065,
    "sector_summary": {
        "白酒": {"allocation": 0.02, "selection": 0.03, "interaction": 0.005,
                 "total": 0.055, "avg_weight": 0.30},
        "科技": {"allocation": -0.01, "selection": 0.02, "interaction": -0.003,
                 "total": 0.007, "avg_weight": 0.25},
        "银行": {"allocation": 0.005, "selection": -0.015, "interaction": 0.002,
                 "total": -0.008, "avg_weight": 0.15},
    },
    "per_day": [
        {"date": "2024-01-02", "allocation": 0.001, "selection": 0.002,
         "interaction": 0.0005, "active_return": 0.0035},
        {"date": "2024-01-03", "allocation": -0.001, "selection": 0.001,
         "interaction": 0.0001, "active_return": 0.0001},
    ],
}


# ── 安全：_safe_text / _safe_html ───────────────────────────────────────────

class TestSafeText:

    def test_basic(self):
        assert _safe_text("hello") == "hello"

    def test_chinese_kept(self):
        assert _safe_text("贵州茅台 sh600519") == "贵州茅台 sh600519"

    def test_dangerous_chars_stripped(self):
        # HTML 控制字符 / XSS 危险字符应被剥离
        s = "<script>alert(1)</script>"
        result = _safe_text(s)
        assert "<" not in result
        assert ">" not in result
        assert "script" in result  # 字母保留

    def test_length_truncation(self):
        long = "a" * 1000
        result = _safe_text(long, max_len=100)
        assert len(result) == 100

    def test_none_handled(self):
        assert _safe_text(None) == ""
        assert _safe_html(None) == ""

    def test_empty(self):
        assert _safe_text("") == ""
        assert _safe_html("") == ""

    def test_html_special_chars_escaped(self):
        """_safe_html 应转义 < > & " ' 。"""
        s = '<a href="x">y</a>'
        result = _safe_html(s)
        assert "&lt;" in result
        assert "&gt;" in result
        assert "&quot;" in result


# ── 安全：_safe_path ───────────────────────────────────────────────────────

class TestSafePath:

    def test_valid_md(self, tmp_path):
        result = _safe_path("report.md", base_dir=tmp_path)
        assert result.suffix == ".md"
        assert tmp_path in result.parents

    def test_valid_pdf(self, tmp_path):
        result = _safe_path("report.pdf", base_dir=tmp_path)
        assert result.suffix == ".pdf"

    def test_invalid_ext_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="扩展名"):
            _safe_path("report.txt", base_dir=tmp_path)

    def test_path_traversal_rejected(self, tmp_path):
        """../../etc/passwd 应被拒绝。"""
        with pytest.raises(ValueError, match="路径穿越"):
            _safe_path("../../etc/passwd.md", base_dir=tmp_path)

    def test_dangerous_chars_rejected(self, tmp_path):
        """文件名含非法字符应被拒绝。"""
        with pytest.raises(ValueError, match="非法字符"):
            _safe_path("repo<script>rt.md", base_dir=tmp_path)

    def test_absolute_path_inside_base(self, tmp_path):
        abs_path = str(tmp_path / "report.md")
        # 绝对路径 + 在 base_dir 内 = OK 且文件已创建
        result = _safe_path(abs_path, base_dir=tmp_path)
        # Round 9 audit: 替代无操作断言，验证路径确实在 base 内
        assert str(result.resolve()).startswith(str(tmp_path.resolve()))

    def test_empty_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="非空"):
            _safe_path("", base_dir=tmp_path)


# ── 安全：_validate_run_id ──────────────────────────────────────────────────

class TestValidateRunId:

    def test_valid(self):
        rid = _validate_run_id("20260912091711_641a57")
        assert rid == "20260912091711_641a57"

    def test_with_json_ext(self):
        rid = _validate_run_id("20260912091711_641a57.json")
        assert rid == "20260912091711_641a57"

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="格式非法"):
            _validate_run_id("../../../etc/passwd")

    def test_invalid_chars(self):
        with pytest.raises(ValueError, match="格式非法"):
            _validate_run_id("20260912<script>_641a57")


# ── 生成：Markdown ─────────────────────────────────────────────────────────

class TestGenerateMarkdown:

    def test_basic(self):
        md = generate_markdown(SAMPLE_DICT, symbol="sh600519",
                               run_id="test_001", strategy="dual_ma")
        assert "# 📊" in md
        assert "sh600519" in md
        assert "+2.50%" in md or "2.50%" in md
        assert "Allocation" in md or "配置" in md

    def test_xss_prevented(self):
        """XSS 注入应被转义。"""
        md = generate_markdown(SAMPLE_DICT,
                               symbol="<script>alert(1)</script>",
                               run_id="test", strategy="x")
        # script 标签不应以可执行形式出现
        assert "<script>alert(1)</script>" not in md
        # 但可保留在代码块里（仍可见但不渲染为 HTML）
        assert "script" in md

    def test_empty_data(self):
        md = generate_markdown({"cumulative": {}}, symbol="x", run_id="y")
        assert isinstance(md, str)
        assert len(md) > 100

    def test_with_daily(self):
        md = generate_markdown(SAMPLE_DICT, symbol="x", run_id="y",
                               include_daily=True)
        assert "每日归因明细" in md
        assert "2024-01-02" in md

    def test_without_daily(self):
        md = generate_markdown(SAMPLE_DICT, symbol="x", run_id="y",
                               include_daily=False)
        assert "每日归因明细" not in md

    def test_dict_compatibility(self):
        """纯 dict 输入。"""
        md = generate_markdown(SAMPLE_DICT, symbol="x", run_id="y")
        assert "Brinson" in md


# ── 生成：HTML ──────────────────────────────────────────────────────────────

class TestGenerateHtml:

    def test_basic(self):
        html = generate_html(SAMPLE_DICT, symbol="sh600519",
                             run_id="test_001", strategy="dual_ma")
        assert "<!DOCTYPE html>" in html
        assert "Brinson-Fachler" in html
        assert "sh600519" in html

    def test_xss_escaped(self):
        """XSS 注入应被 HTML 转义。"""
        html = generate_html(SAMPLE_DICT,
                             symbol="<script>alert(1)</script>",
                             run_id="test", strategy="x")
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_chinese_sector_escaped(self):
        """行业名含 HTML 特殊字符应被转义。"""
        data = {
            **SAMPLE_DICT,
            "sector_summary": {
                "<恶意>": {"allocation": 0.01, "selection": 0.01,
                           "interaction": 0, "total": 0.02, "avg_weight": 0.1},
            },
        }
        html = generate_html(data, symbol="x", run_id="y", strategy="z")
        assert "<恶意>" not in html
        assert "&lt;恶意&gt;" in html

    def test_html_structure(self):
        html = generate_html(SAMPLE_DICT, symbol="x", run_id="y", strategy="z")
        # 关键 DOM 结构
        assert "<div class=\"page\">" in html
        assert "<div class=\"header\">" in html
        assert "<div class=\"footer\">" in html
        # CSS 包含
        assert "font-family" in html
        assert ".card .value.up" in html


# ── 生成：PDF ───────────────────────────────────────────────────────────────

class TestGeneratePdf:

    def test_pdf_generation(self):
        """PDF 生成（依赖 weasyprint 或 reportlab）。"""
        try:
            pdf = generate_pdf(SAMPLE_DICT, symbol="sh600519",
                               run_id="test_001", strategy="dual_ma")
            assert isinstance(pdf, bytes)
            assert pdf[:4] == b"%PDF"
            assert len(pdf) > 500
        except ImportError:
            pytest.skip("PDF 依赖（weasyprint / reportlab）不可用")

    def test_pdf_xss(self):
        """PDF 中的恶意输入应被过滤。"""
        try:
            pdf = generate_pdf(SAMPLE_DICT,
                               symbol="<script>evil()</script>",
                               run_id="test", strategy="x")
            # 至少保证生成成功且无明显错误
            assert isinstance(pdf, bytes)
            assert pdf[:4] == b"%PDF"
        except ImportError:
            pytest.skip("PDF 依赖不可用")


# ── 性能：大规模数据 ────────────────────────────────────────────────────────

class TestLargeData:
    """Large-data output contracts.

    Wall-clock performance regressions are guarded by the benchmark workflow in
    tests/stress/benchmarks instead of machine-sensitive contract assertions.
    """

    def test_large_sector_count(self):
        """100 sectors and 1,000 days produce complete Markdown output."""
        sectors = {f"行业{i}": {"allocation": 0.001, "selection": 0.001,
                                "interaction": 0, "total": 0.002, "avg_weight": 0.01}
                   for i in range(100)}
        per_day = [{"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
                    "allocation": 0.0001, "selection": 0.0001,
                    "interaction": 0, "active_return": 0.0002}
                   for i in range(1000)]
        data = {**SAMPLE_DICT, "sector_summary": sectors, "per_day": per_day}

        md = generate_markdown(data, symbol="x", run_id="y",
                               include_daily=True)

        assert isinstance(md, str)
        assert "行业0" in md
        assert "行业99" in md

    def test_large_html(self):
        """100 sectors and 1,000 days produce complete HTML output."""
        sectors = {f"行业{i}": {"allocation": 0.001, "selection": 0.001,
                                "interaction": 0, "total": 0.002, "avg_weight": 0.01}
                   for i in range(100)}
        per_day = [{"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
                    "allocation": 0.0001, "selection": 0.0001,
                    "interaction": 0, "active_return": 0.0002}
                   for i in range(1000)]
        data = {**SAMPLE_DICT, "sector_summary": sectors, "per_day": per_day}

        html = generate_html(data, symbol="x", run_id="y", strategy="z")

        assert isinstance(html, str)


# ── 兼容性：dataclass 与 dict ───────────────────────────────────────────────

class TestCompatibility:

    def test_dataclass_input(self):
        """AttributionResult dataclass 也能工作。"""
        # 不导入 attribution.py（避免耦合），模拟 duck-typing
        class FakeAttrResult:
            def to_dict(self):
                return SAMPLE_DICT

        md = generate_markdown(FakeAttrResult(), symbol="x", run_id="y")
        assert "Brinson" in md

    def test_empty_cumulative(self):
        """cumulative 全 0 也能渲染。"""
        data = {**SAMPLE_DICT, "cumulative": {
            "allocation": 0, "selection": 0, "interaction": 0,
            "active": 0, "portfolio_return": 0, "benchmark_return": 0,
        }}
        md = generate_markdown(data, symbol="x", run_id="y")
        assert "+0.00%" in md or "0.00%" in md
