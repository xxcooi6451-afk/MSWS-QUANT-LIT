"""M3/M4/M5 综合回归测试。

覆盖：
  - M5: 交互式 HTML（Chart.js）
  - M4: Jinja2 模板引擎
  - M3: WebSocket 实时看板
  - 性能 / 安全 / DoS 防护
"""
import math
import time

import pytest

# ── M5 交互式 HTML ──────────────────────────────────────────────────────


class TestM5InteractiveHTML:
    """M5: Chart.js 交互式 HTML 生成。"""

    def _sample(self):
        return {
            "cumulative": {"portfolio_return": 0.1, "benchmark_return": 0.05, "active": 0.05},
            "info_ratio": 0.85,
            "sector_summary": {
                "Tech": {"allocation": 0.02, "selection": 0.01, "interaction": 0.005,
                         "total": 0.035, "avg_weight": 0.1, "benchmark_weight": 0.08},
                "Bank": {"allocation": -0.01, "selection": 0.0, "interaction": -0.005,
                         "total": -0.015, "avg_weight": 0.05, "benchmark_weight": 0.07},
            },
            "per_day": [
                {"date": "2024-01-01", "allocation": 0.001, "selection": 0.002,
                 "interaction": 0.0, "active_return": 0.003,
                 "portfolio_return": 0.005, "benchmark_return": 0.002},
                {"date": "2024-01-02", "allocation": 0.001, "selection": -0.001,
                 "interaction": 0.0, "active_return": 0.0,
                 "portfolio_return": -0.001, "benchmark_return": -0.001},
            ],
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }

    def test_basic_generation(self):
        """基本生成。"""
        from quant.backtest.report_interactive import generate_interactive_html
        html = generate_interactive_html(self._sample())
        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        assert "<canvas" in html
        # 必须包含 4 个 canvas
        assert html.count("<canvas") == 4

    def test_chartjs_cdn_included(self):
        """Chart.js CDN 链接必须存在。"""
        from quant.backtest.report_interactive import generate_interactive_html
        html = generate_interactive_html(self._sample())
        assert "chart.js" in html.lower()
        assert "chartjs-plugin-zoom" in html.lower()

    def test_data_extraction(self):
        """_extract_interactive_data 返回正确结构。"""
        from quant.backtest.report_interactive import _extract_interactive_data
        data = _extract_interactive_data(self._sample())
        assert "cumulative" in data
        assert "timeline" in data
        assert "waterfall" in data
        assert "weight" in data
        assert "daily_rows" in data
        # 累计归因：3 因子 + 总超额
        assert len(data["cumulative"]["labels"]) == 2
        assert len(data["cumulative"]["alloc"]) == 2
        assert len(data["cumulative"]["total"]) == 2

    def test_cumulative_calculation(self):
        """累计曲线正确（cumsum）。"""
        from quant.backtest.report_interactive import _extract_interactive_data
        data = {
            "per_day": [
                {"date": "d1", "allocation": 0.01, "selection": 0.02,
                 "interaction": 0.005, "active_return": 0.035},
                {"date": "d2", "allocation": 0.01, "selection": 0.02,
                 "interaction": 0.005, "active_return": 0.035},
            ],
            "sector_summary": {},
            "cumulative": {},
        }
        out = _extract_interactive_data(data)
        # 第 2 天累计 ≈ 0.035 (compounded)，但 cumsum 是简单累加
        # 我们用 _running_product：cum = (1+a)*(1+s)*(1+i) - 1
        # d1: (1.01)(1.02)(1.005) - 1 ≈ 0.0351
        # d2: (1.0351)(1.0351) - 1 ≈ 0.0714
        assert math.isfinite(out["cumulative"]["alloc"][0])
        assert out["cumulative"]["alloc"][1] > out["cumulative"]["alloc"][0]

    def test_xss_safe(self):
        """XSS 输入被转义。"""
        from quant.backtest.report_interactive import generate_interactive_html
        data = self._sample()
        html = generate_interactive_html(data, symbol="<script>alert(1)</script>")
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_empty_data(self):
        """空数据生成正常。"""
        from quant.backtest.report_interactive import generate_interactive_html
        html = generate_interactive_html({"cumulative": {}, "sector_summary": {}, "per_day": []})
        assert isinstance(html, str)
        assert "<canvas" in html


# ── M4 Jinja2 模板引擎 ──────────────────────────────────────────────────


class TestM4TemplateEngine:
    """M4: Jinja2 自定义模板引擎。"""

    def _sample(self):
        return {
            "cumulative": {"portfolio_return": 0.1, "benchmark_return": 0.05, "active": 0.05},
            "info_ratio": 0.85,
            "sector_summary": {"Tech": {"allocation": 0.02, "selection": 0.01,
                                         "interaction": 0.005, "total": 0.035,
                                         "avg_weight": 0.1, "benchmark_weight": 0.08}},
            "per_day": [{"date": "2024-01-01", "allocation": 0.001,
                          "selection": 0.002, "interaction": 0.0, "active_return": 0.003}],
            "start_date": "2024-01-01", "end_date": "2024-12-31",
        }

    def test_default_template(self):
        """默认模板渲染。"""
        from quant.backtest.report_template import DEFAULT_TEMPLATE, render_template
        out = render_template(DEFAULT_TEMPLATE, self._sample(),
                               symbol="sh600519", run_id="r1", strategy="dual_ma")
        assert "sh600519" in out
        assert "+10.00%" in out or "10.00%" in out

    def test_custom_template(self):
        """自定义模板变量替换。"""
        from quant.backtest.report_template import render_template
        tmpl = """Symbol: {{ symbol }} | Strategy: {{ strategy }}
Cumulative: {{ helpers.fmt_pct(attr.cumulative.portfolio_return) }}
"""
        out = render_template(tmpl, self._sample(),
                               symbol="sh600519", strategy="dual_ma",
                               enable_chart=False)
        assert "Symbol: sh600519" in out
        assert "Strategy: dual_ma" in out
        assert "Cumulative: +10.00%" in out

    def test_xss_autoescape(self):
        """autoescape 默认开启防 XSS。"""
        from quant.backtest.report_template import render_template
        tmpl = """{{ user_input }}"""
        out = render_template(tmpl, {}, enable_chart=False,
                                extra_context={"user_input": "<script>alert(1)</script>"})
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_strict_undefined_raises(self):
        """StrictUndefined: 未定义变量报错。"""
        from quant.backtest.report_template import render_template
        tmpl = """{{ nonexistent_var }}"""
        with pytest.raises(ValueError, match="未定义"):
            render_template(tmpl, {}, enable_chart=False)

    def test_size_limit(self):
        """超大模板被拒。"""
        from quant.backtest.report_template import _MAX_TEMPLATE_SIZE, render_template
        big = "x" * (_MAX_TEMPLATE_SIZE + 1)
        with pytest.raises(ValueError, match="过大"):
            render_template(big, {}, enable_chart=False)

    def test_empty_template(self):
        """空模板被拒。"""
        from quant.backtest.report_template import render_template
        with pytest.raises(ValueError, match="空"):
            render_template("", {}, enable_chart=False)

    def test_template_syntax_error(self):
        """模板语法错误友好提示。"""
        from quant.backtest.report_template import render_template
        tmpl = """{% if x %}no endif"""  # 缺 endif
        with pytest.raises(ValueError, match="语法错误"):
            render_template(tmpl, {}, enable_chart=False)

    def test_safe_text_helper(self):
        """helpers.safe_text 去除控制字符。"""
        from quant.backtest.report_template import render_template
        tmpl = """{{ helpers.safe_text(name) }}"""
        out = render_template(tmpl, {}, enable_chart=False,
                               extra_context={"name": "ab\x00cd\x1f"})
        assert "\x00" not in out
        assert "\x1f" not in out

    def test_chart_injection(self):
        """图表注入 helpers。"""
        from quant.backtest.report_template import render_template
        tmpl = """{{ charts.cumulative_svg }}"""
        out = render_template(tmpl, self._sample(),
                               symbol="sh600519", enable_chart=True)
        # 要么是 SVG，要么是占位符
        assert "img" in out or "不可用" in out

    def test_extra_context(self):
        """extra_context 允许传递自定义变量。"""
        from quant.backtest.report_template import render_template
        tmpl = """{{ custom }}"""
        out = render_template(tmpl, {}, enable_chart=False,
                               extra_context={"custom": "hello"})
        assert out.strip() == "hello"


# ── M3 实时看板 ──────────────────────────────────────────────────────


class TestM3Dashboard:
    """M3: WebSocket 实时看板。"""

    def test_random_tick_provider(self):
        """RandomTickProvider 生成合理数据。"""
        from quant.backtest.report_dashboard import RandomTickProvider
        p = RandomTickProvider(seed=42)
        ticks = [p.fetch_tick() for _ in range(100)]
        assert len(ticks) == 100
        assert all("cumulative" in t for t in ticks)
        assert all("portfolio_return" in t for t in ticks)
        # 累计收益单调累积
        cps = [t["cumulative"]["portfolio_return"] for t in ticks]
        assert cps[-1] != cps[0]

    def test_random_provider_deterministic(self):
        """同 seed 数据一致。"""
        from quant.backtest.report_dashboard import RandomTickProvider
        p1 = RandomTickProvider(seed=123)
        p2 = RandomTickProvider(seed=123)
        for _ in range(10):
            assert p1.fetch_tick()["portfolio_return"] == p2.fetch_tick()["portfolio_return"]

    def test_dashboard_html_contains_canvas(self):
        """Dashboard HTML 含 canvas + WebSocket。"""
        from quant.backtest.report_dashboard import render_dashboard_page
        page = render_dashboard_page(max_points=100)
        assert "<canvas" in page
        assert "WebSocket" in page or "ws" in page
        assert "chart.js" in page.lower()

    def test_dashboard_html_max_points_substituted(self):
        """max_points 占位符正确替换。"""
        from quant.backtest.report_dashboard import render_dashboard_page
        page = render_dashboard_page(max_points=500)
        assert "500" in page

    def test_broadcaster_register(self):
        """Broadcaster 注册 / 注销客户端。"""
        from quant.backtest.report_dashboard import TickBroadcaster
        b = TickBroadcaster()
        assert b.client_count() == 0
        ws1 = object()
        ws2 = object()
        b.register(ws1)
        b.register(ws2)
        assert b.client_count() == 2
        b.unregister(ws1)
        assert b.client_count() == 1

    def test_broadcaster_max_clients(self):
        """超过 max_clients 抛错。"""
        from quant.backtest.report_dashboard import TickBroadcaster
        b = TickBroadcaster(max_clients=2)
        b.register(object())
        b.register(object())
        with pytest.raises(RuntimeError, match="上限"):
            b.register(object())

    def test_broadcaster_thread_safe(self):
        """Broadcaster 多线程并发安全。"""
        import threading

        from quant.backtest.report_dashboard import TickBroadcaster
        b = TickBroadcaster(max_clients=1000)

        def worker(n):
            for _ in range(50):
                ws = object()
                b.register(ws)
                b.unregister(ws)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert b.client_count() == 0  # 所有都注销了


# ── 性能测试 ──────────────────────────────────────────────────────────


class TestPerformance:
    """性能 / 大数据测试。"""

    def test_interactive_html_under_500ms(self):
        """M5: 中等数据 (10 sectors + 100 days) 应 < 500ms。"""
        from quant.backtest.report_interactive import generate_interactive_html
        sectors = {
            f"s{i}": {"allocation": 0.001, "selection": 0.001, "interaction": 0,
                      "total": 0.002, "avg_weight": 0.01, "benchmark_weight": 0.005}
            for i in range(10)
        }
        per_day = [
            {"date": f"2024-{(i//30)+1:02d}-{(i%30)+1:02d}",
             "allocation": 0.0001, "selection": 0.0001, "interaction": 0,
             "active_return": 0.0002, "portfolio_return": 0.0005,
             "benchmark_return": 0.0003}
            for i in range(100)
        ]
        data = {"cumulative": {"portfolio_return": 0.05, "benchmark_return": 0.02,
                                "active": 0.03},
                "info_ratio": 0.85, "sector_summary": sectors, "per_day": per_day,
                "start_date": "2024-01-01", "end_date": "2024-12-31"}
        t0 = time.perf_counter()
        generate_interactive_html(data)
        elapsed = (time.perf_counter() - t0) * 1000
        assert elapsed < 500, f"M5 HTML {elapsed:.0f}ms > 500ms"

    def test_template_render_fast(self):
        """M4: 模板渲染应 < 100ms。"""
        from quant.backtest.report_template import render_template
        data = {
            "cumulative": {"portfolio_return": 0.1, "benchmark_return": 0.05,
                            "active": 0.05},
            "info_ratio": 0.85,
            "sector_summary": {
                f"s{i}": {"allocation": 0.001, "selection": 0.001, "interaction": 0,
                           "total": 0.002, "avg_weight": 0.01}
                for i in range(10)
            },
            "per_day": [], "start_date": "2024-01-01", "end_date": "2024-12-31",
        }
        t0 = time.perf_counter()
        render_template("Symbol: {{ symbol }}", data, symbol="x", enable_chart=False)
        elapsed = (time.perf_counter() - t0) * 1000
        assert elapsed < 100, f"M4 template {elapsed:.0f}ms > 100ms"
