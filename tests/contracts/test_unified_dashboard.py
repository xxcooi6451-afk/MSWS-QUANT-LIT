"""tests/contracts/test_unified_dashboard.py

Contract tests for unified_dashboard.py:
  1. render_unified_dashboard 产出 HTML >5KB（含三个 Tab 全部占位）
  2. 缺数据时仅显示占位符，不抛错
  3. 全部数据齐全时产出 HTML 含 WF / MFA / Strategy Compare 三个 Tab 字符串
  4. 策略对比 Tab 中，Sharpe / Annual Return / MaxDD 三个对比字段齐全
  5. Chart.js 净值曲线 JSON 变量嵌入 <script> 标签
  6. BacktestService.render_unified_dashboard 调用走通：mock WF + mock MFA + 3 策略 mock run
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

# ── Mock 数据构建 ───────────────────────────────────────────────────────────

def _mock_wf_result():
    """构造假的 WFResult。"""
    from quant.backtest.walk_forward import WFFoldResult, WFResult, WFWindow

    fold = WFFoldResult(
        window=WFWindow(
            index=0,
            train_start=date(2022, 1, 1),
            train_end=date(2023, 12, 31),
            test_start=date(2024, 1, 1),
            test_end=date(2024, 6, 30),
            best_params={"short": 5, "long": 20},
        ),
        is_metrics={"sharpe": 1.2, "total_return": 0.15},
        oos_metrics={"sharpe": 0.8, "total_return": 0.05},
        is_run={"metrics": {"sharpe": 1.2}},
        oos_run={"metrics": {"sharpe": 0.8}},
        oos_full_nav=[
            {"date": "2024-01-02", "value": 100000.0},
            {"date": "2024-01-03", "value": 101200.0},
            {"date": "2024-01-04", "value": 100800.0},
            {"date": "2024-01-05", "value": 102400.0},
            {"date": "2024-01-08", "value": 103100.0},
            {"date": "2024-01-09", "value": 104000.0},
        ],
    )

    return WFResult(
        config={
            "code": "000001",
            "type": "ma_cross",
            "train_months": 24,
            "test_months": 6,
            "step_months": 3,
            "cash": 100000,
        },
        folds=[fold],
        oos_equity=fold.oos_full_nav,
        oos_metrics={"annual_return": 0.08, "sharpe": 0.8, "max_drawdown": -0.06},
        aggregated_metrics={
            "is_sharpe": {"mean": 1.2, "median": 1.1, "std": 0.2},
            "oos_sharpe": {"mean": 0.8, "median": 0.75, "std": 0.1},
        },
        deflated_sharpe=1.5,
        n_windows=1,
        warnings=[],
    )


def _mock_mfa_result():
    """构造假的 MultiFactorAttributionResult。"""

    class MockMFA:
        cumulative_alpha = 0.0234
        cumulative_total_active = 0.0512
        cumulative_factor_contrib = {
            "mkt_excess": 0.015,
            "smb": 0.008,
            "hml": -0.004,
            "mom": 0.012,
        }
        factor_names = ("mkt_excess", "smb", "hml", "mom")
        start_date = "2024-01-01"
        end_date = "2024-06-30"
        n_days = 120
        regression = None

        def __init__(self):
            self.cumulative_alpha = 0.0234
            self.cumulative_total_active = 0.0512
            self.cumulative_factor_contrib = {
                "mkt_excess": 0.015,
                "smb": 0.008,
                "hml": -0.004,
                "mom": 0.012,
            }
            self.factor_names = ("mkt_excess", "smb", "hml", "mom")
            self.start_date = "2024-01-01"
            self.end_date = "2024-06-30"
            self.n_days = 120
            self.regression = None

    return MockMFA()


def _mock_strategy_runs():
    """构造 3 个策略 mock run。"""
    nav_base = [
        {"date": "2024-01-02", "value": 100000.0},
        {"date": "2024-01-03", "value": 101000.0},
        {"date": "2024-01-04", "value": 100500.0},
        {"date": "2024-01-05", "value": 102000.0},
        {"date": "2024-01-08", "value": 103000.0},
        {"date": "2024-01-09", "value": 104000.0},
    ]
    bench = [
        {"date": "2024-01-02", "value": 100000.0},
        {"date": "2024-01-03", "value": 100500.0},
        {"date": "2024-01-04", "value": 100200.0},
        {"date": "2024-01-05", "value": 100800.0},
        {"date": "2024-01-08", "value": 101000.0},
        {"date": "2024-01-09", "value": 101500.0},
    ]

    return [
        {
            "name": "双均线策略",
            "metrics": {
                "sharpe": 1.25,
                "annual_return": 0.12,
                "max_drawdown": -0.08,
                "total_return": 0.04,
                "win_rate": 55.5,
                "final_value": 104000.0,
            },
            "nav": nav_base,
            "bench": bench,
        },
        {
            "name": "MACD策略",
            "metrics": {
                "sharpe": 0.95,
                "annual_return": 0.08,
                "max_drawdown": -0.12,
                "total_return": 0.03,
                "win_rate": 52.0,
                "final_value": 103000.0,
            },
            "nav": [{"date": d["date"], "value": d["value"] * 0.98} for d in nav_base],
            "bench": bench,
        },
        {
            "name": "RSI策略",
            "metrics": {
                "sharpe": 0.72,
                "annual_return": 0.06,
                "max_drawdown": -0.15,
                "total_return": 0.02,
                "win_rate": 48.0,
                "final_value": 102000.0,
            },
            "nav": [{"date": d["date"], "value": d["value"] * 0.95} for d in nav_base],
            "bench": bench,
        },
    ]


# ── 测试：占位符（缺数据）─────────────────────────────────────────────────

class TestUnifiedDashboardPlaceholder:
    """缺数据时仅显示占位符，不抛错。"""

    def test_all_none_no_exception(self, tmp_path):
        """全部 None 时不抛异常。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        # 不应抛异常
        result = render_unified_dashboard(
            wf_result=None,
            mfa_result=None,
            strategy_runs=None,
            output_path=out,
        )
        assert result == out
        assert out.exists()
        assert out.stat().st_size > 1000  # 有内容

    def test_partial_data_no_exception(self, tmp_path):
        """仅 MFA 数据时不抛异常。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        result = render_unified_dashboard(
            wf_result=None,
            mfa_result=_mock_mfa_result(),
            strategy_runs=None,
            output_path=out,
        )
        assert result == out
        html = out.read_text(encoding="utf-8")
        # 含有占位符或实际内容
        assert len(html) > 1000


# ── 测试：净值 SVG ──────────────────────────────────────────────────────

class TestEquitySvg:
    """直接锁定统一看板净值 SVG 的降级输出。"""

    def test_equity_svg_renders_portfolio_benchmark_area_and_ticks(self):
        from quant.backtest.unified_dashboard import _equity_svg

        nav = [
            {"date": "2024-01-02", "value": 100.0},
            {"date": "2024-02-01", "value": 110.0},
            {"date": "2024-03-01", "value": 105.0},
        ]
        bench = [
            {"date": "2024-01-02", "value": 200.0},
            {"date": "2024-02-01", "value": 204.0},
            {"date": "2024-03-01", "value": 202.0},
        ]

        svg = _equity_svg(nav, bench)

        assert svg.startswith("<svg")
        assert svg.rstrip().endswith("</svg>")
        assert svg.count("<polyline") == 2
        assert svg.count("<polygon") == 1
        assert "2024-01" in svg
        assert "2024-02" in svg
        assert "2024-03" in svg
        assert "stroke-dasharray=\"6,3\"" in svg
        assert ">组合<" in svg
        assert ">基准<" in svg

    def test_equity_svg_empty_nav_uses_placeholder(self):
        from quant.backtest.unified_dashboard import _equity_svg

        svg = _equity_svg([])

        assert "暂无净值数据" in svg
        assert "<svg" not in svg


# ── 测试：全部数据齐全 ────────────────────────────────────────────────────

class TestUnifiedDashboardFull:
    """三个模块数据齐全时的输出验证。"""

    def test_file_size_minimum(self, tmp_path):
        """HTML 文件 >5KB（含三个 Tab 全部占位）。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=_mock_wf_result(),
            mfa_result=_mock_mfa_result(),
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )

        size = out.stat().st_size
        assert size > 5 * 1024, f"HTML 大小 {size} < 5KB"

    def test_tab_strings_present(self, tmp_path):
        """HTML 含 WF / MFA / Strategy Compare 三个 Tab 字符串。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=_mock_wf_result(),
            mfa_result=_mock_mfa_result(),
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        # Tab 按钮文字
        assert "Walk-Forward" in html
        assert "多因子归因" in html
        assert "策略对比" in html
        assert "综合摘要" in html
        # 各 Tab 激活 ID
        assert 'id="tab-wf"' in html
        assert 'id="tab-mfa"' in html
        assert 'id="tab-strategy"' in html
        assert 'id="tab-summary"' in html

    def test_wf_content_rendered(self, tmp_path):
        """WF 模块含 DSR / OOS 指标内容。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=_mock_wf_result(),
            mfa_result=None,
            strategy_runs=None,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert "Deflated Sharpe" in html
        assert "1.5000" in html  # DSR value
        assert "OOS 年化收益" in html

    def test_wf_content_preserves_sections_and_fold_table(self):
        """锁定 Walk-Forward 区块的配置、指标卡、图表和窗口表。"""
        from quant.backtest.unified_dashboard import _render_wf_content

        html = _render_wf_content(_mock_wf_result())

        assert "训练窗口" in html
        assert "24 月" in html
        assert "Deflated Sharpe Score" in html
        assert "OOS 年化收益" in html
        assert "OOS 最大回撤" in html
        assert "显著（DSR > 1，过拟合风险低）" in html
        assert "OOS 净值曲线" in html
        assert "<svg" in html
        assert "窗口详情（IS vs OOS）" in html
        assert "2022-01-01" in html
        assert "2024-06-30" in html
        assert ">1.200<" in html
        assert ">0.800<" in html
        assert ">+15.00%<" in html
        assert ">+5.00%<" in html

    def test_mfa_content_rendered(self, tmp_path):
        """MFA 模块含因子贡献内容。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=None,
            mfa_result=_mock_mfa_result(),
            strategy_runs=None,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert "累计 Alpha" in html
        assert "mkt_excess" in html
        assert "smb" in html

    def test_strategy_comparison_table(self, tmp_path):
        """策略对比 Tab 含 Sharpe / Annual Return / MaxDD 三个字段。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=None,
            mfa_result=None,
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        # 表格头部
        assert "Sharpe" in html
        assert "年化收益" in html or "Annual" in html
        assert "最大回撤" in html or "MaxDD" in html
        # 策略名称
        assert "双均线策略" in html
        assert "MACD策略" in html
        assert "RSI策略" in html
        # 具体数值
        assert "1.250" in html  # Sharpe of 双均线
        assert "12.00%" in html or "0.12" in html  # Annual return

    def test_chart_js_json_embedded(self, tmp_path):
        """Chart.js 净值曲线 JSON 变量嵌入 <script> 标签。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=None,
            mfa_result=None,
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        # Chart.js CDN
        assert "chart.js" in html.lower()
        # JSON 数据嵌入
        assert "<script>" in html
        assert "_strategyChartData" in html or "strategyChartData" in html
        # JSON 结构含 datasets
        assert '"datasets"' in html
        assert '"labels"' in html
        # 策略名在 JSON 中
        assert "双均线策略" in html or "&#x53CC;&#x5747;&#x7EBF;&#x7B56;&#x7565;" in html

    def test_no_xss_vulnerability(self, tmp_path):
        """所有用户数据经 html.escape 处理，无 XSS。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        # 构造含 XSS payload 的策略名
        runs = [{
            "name": '<script>alert("xss")</script>',
            "metrics": {"sharpe": 1.0, "annual_return": 0.1,
                        "max_drawdown": -0.05, "total_return": 0.05,
                        "win_rate": 50.0, "final_value": 105000.0},
            "nav": [{"date": "2024-01-02", "value": 100000.0}],
            "bench": [{"date": "2024-01-02", "value": 100000.0}],
        }]

        out = tmp_path / "xss.html"
        render_unified_dashboard(
            wf_result=None, mfa_result=None,
            strategy_runs=runs, output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        # script 标签不应出现在策略名位置（应被转义）
        assert "<script>alert" not in html
        # 转义后应包含 &lt;script&gt;
        assert "&lt;script&gt;" in html or "script" not in html.split("双均线")[0].split("策略")[0]


# ── 测试：BacktestService ─────────────────────────────────────────────────

class TestBacktestServiceUnified:
    """BacktestService.render_unified_dashboard 走通 mock 数据。"""

    def test_service_renders_mock_data(self, tmp_path, monkeypatch):
        """mock WF + mock MFA + 3 策略，输出 HTML >5KB。"""
        # Patch render_unified_dashboard to avoid real backtest
        rendered = {}

        def _mock_render(wf_result=None, mfa_result=None,
                         strategy_runs=None, output_path=None, title=None,
                         similarity_analysis=None):
            rendered["wf"] = wf_result
            rendered["mfa"] = mfa_result
            rendered["sr"] = strategy_runs
            rendered["path"] = str(output_path)
            rendered["sim"] = similarity_analysis
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            # 写入假 HTML
            out.write_text("<!DOCTYPE html><html><body>mock</body></html>", encoding="utf-8")
            return out

        monkeypatch.setattr(
            "quant.backtest.unified_dashboard.render_unified_dashboard",
            _mock_render,
        )

        # Import after monkeypatch
        from quant.services.backtest_service import (
            render_unified_dashboard as svc_render,
        )

        out = tmp_path / "svc_dashboard.html"
        result = svc_render(
            wf_config=None,
            mfa_config=None,
            strategy_runs=_mock_strategy_runs(),
            output_path=str(out),
        )

        assert result == str(out)
        assert out.exists()
        assert out.stat().st_size > 40  # mock HTML content

    def test_service_default_output_path(self, tmp_path, monkeypatch):
        """默认路径为 deploy/dashboard/<timestamp>.html。"""
        captured_path = {}

        def _mock_render(wf_result=None, mfa_result=None,
                         strategy_runs=None, output_path=None, title=None,
                         similarity_analysis=None):
            captured_path["p"] = output_path
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("<!DOCTYPE html>", encoding="utf-8")
            return out

        monkeypatch.setattr(
            "quant.backtest.unified_dashboard.render_unified_dashboard",
            _mock_render,
        )

        from quant.services.backtest_service import (
            render_unified_dashboard as svc_render,
        )

        result = svc_render(strategy_runs=_mock_strategy_runs())
        assert "dashboard" in result
        assert result.endswith(".html")


# ── 测试：综合摘要 Tab ─────────────────────────────────────────────────────

class TestSummaryTab:
    """综合摘要 Tab 的关键指标卡。"""

    def test_summary_has_wf_card(self, tmp_path):
        """有 WF 数据时综合摘要显示 OOS Sharpe。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=_mock_wf_result(),
            mfa_result=None,
            strategy_runs=None,
            output_path=out,
        )
        html = out.read_text(encoding="utf-8")
        assert "Walk-Forward" in html or "OOS Sharpe" in html

    def test_summary_has_strategy_card(self, tmp_path):
        """有策略数据时综合摘要显示 Top 策略。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=None,
            mfa_result=None,
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )
        html = out.read_text(encoding="utf-8")
        assert "Top 策略" in html or "双均线策略" in html


# ── 测试：Tab 切换 JS ──────────────────────────────────────────────────────

class TestTabSwitching:
    """Tab 切换 JS 功能。"""

    def test_tab_js_present(self, tmp_path):
        """HTML 含 showTab JS 函数。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=None,
            mfa_result=None,
            strategy_runs=None,
            output_path=out,
        )
        html = out.read_text(encoding="utf-8")
        assert "showTab" in html
        assert "tab-content" in html
        assert "tab-btn" in html or "tab-btn" in html.replace(" ", "")

    def test_all_inline_no_external_css(self, tmp_path):
        """CSS/JS 全 inline，无外部样式表链接（除 Chart.js CDN）。"""
        from quant.backtest.unified_dashboard import render_unified_dashboard

        out = tmp_path / "dashboard.html"
        render_unified_dashboard(
            wf_result=_mock_wf_result(),
            mfa_result=_mock_mfa_result(),
            strategy_runs=_mock_strategy_runs(),
            output_path=out,
        )
        html = out.read_text(encoding="utf-8")
        # 不应有 <link rel="stylesheet" 外部引用
        assert '<link ' not in html
        # 应有内联 <style> 块
        assert "<style>" in html
        # 应有 <script> 块
        assert "<script>" in html
