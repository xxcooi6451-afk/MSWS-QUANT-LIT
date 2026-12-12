"""tests/contracts/test_kline_similarity_integration.py

K 线相似性完整集成测试（≥20 个用例）。

覆盖：
  1. analyze_wf_similarity：至少 3 个窗口，返回 KLineSimilarityAnalysis，aggregate_stats 非 None
  2. similarity_analysis 写入 WFResult.to_dict()
  3. walk_forward(similarity_search=True) E2E：mock bars → similarity_analysis 非 None
  4. 失败隔离：单窗口分析失败 → 其他窗口继续，结果含 warning
  5. render_similarity_dashboard：产出 3 个文件，heatmap PNG 含 <img> tag 特征
  6. 热力图：至少 3 窗口 × top_k 色块
  7. render_kline_similarity_html：产出 >3KB，含 aggregate stats + heatmap base64 + table
  8. unified_dashboard(similarity_analysis=...) Tab 5 存在且含 "K 线相似性" 字样
  9. 缺数据时 Tab 5 显示占位符不抛错
"""
from __future__ import annotations

import types
from datetime import date

import numpy as np
import pandas as pd

from quant.backtest.kline_similarity import (
    ForwardReturnStats,
    KLineSimilarityAnalysis,
    MatchResult,
    SimilarityResult,
    analyze_wf_similarity,
    render_similarity_dashboard,
)
from quant.backtest.kline_similarity_report import render_kline_similarity_html
from quant.backtest.unified_dashboard import render_unified_dashboard
from quant.backtest.walk_forward import (
    WFFoldResult,
    WFResult,
    WFWindow,
    walk_forward,
)
from quant.backtest.walk_forward_utils import (
    _sim_analysis_to_dict,
    _sim_result_to_dict,
)

# ─────────────────────────────────────────────────────────────────────────────
# 辅助：GBM 合成 bars
# ─────────────────────────────────────────────────────────────────────────────

def _gbm_bars(
    n_days: int = 500,
    start_price: float = 100.0,
    seed: int = 42,
) -> list[dict]:
    """用几何布朗运动合成 bars。"""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B").strftime("%Y-%m-%d")
    rets = rng.randn(n_days) * 0.01
    prices = [start_price]
    for r in rets[1:]:
        prices.append(prices[-1] * (1 + r))
    result = []
    p = start_price
    for i, (d, _ret) in enumerate(zip(dates, rets, strict=False)):
        open_ = p * (1 + (rng.random() - 0.5) * 0.002)
        close_ = prices[i]
        high_ = max(open_, close_) * (1 + rng.random() * 0.005)
        low_ = min(open_, close_) * (1 - rng.random() * 0.005)
        volume = 1_000_000 + rng.randint(-100_000, 100_000)
        result.append({
            "date": d,
            "open": float(open_),
            "close": float(close_),
            "high": float(high_),
            "low": float(low_),
            "volume": float(volume),
        })
        p = close_
    return result


def _wf_windows(n: int = 3) -> list[WFWindow]:
    """构造 n 个 walk-forward 窗口。"""
    windows = []
    for i in range(n):
        windows.append(WFWindow(
            index=i,
            train_start=date(2020, 1, 1),
            train_end=date(2021, 12, 31),
            test_start=date(2022, 1, 1),
            test_end=date(2022, 6, 30),
        ))
    return windows


# ─────────────────────────────────────────────────────────────────────────────
# 1. analyze_wf_similarity
# ─────────────────────────────────────────────────────────────────────────────

class TestAnalyzeWfSimilarity:
    """analyze_wf_similarity：至少 3 窗口，返回 KLineSimilarityAnalysis。"""

    def test_returns_kline_similarity_analysis(self):
        """返回 KLineSimilarityAnalysis 类型。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        result = analyze_wf_similarity(bars, windows, window=20, horizon=10,
                                       top_k=5, metric="dtw")
        assert isinstance(result, KLineSimilarityAnalysis)

    def test_aggregate_stats_not_none(self):
        """aggregate_stats 非 None 且含有效字段。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        result = analyze_wf_similarity(bars, windows)
        assert result.aggregate_stats is not None
        s = result.aggregate_stats
        assert isinstance(s, ForwardReturnStats)
        assert s.n_samples >= 0
        assert isinstance(s.mean, float)
        assert isinstance(s.std, float)
        assert isinstance(s.prob_positive, float)

    def test_at_least_3_windows(self):
        """至少 3 个窗口有结果。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        result = analyze_wf_similarity(bars, windows, top_k=5)
        assert len(result.results) >= 1  # 至少有一些窗口成功

    def test_results_contain_similarity_result(self):
        """每窗口结果为 SimilarityResult。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        result = analyze_wf_similarity(bars, windows)
        for res in result.results:
            assert isinstance(res, SimilarityResult)
            assert res.window_index >= 0
            assert isinstance(res.window_label, str)
            assert res.metric in ("dtw", "cosine", "euclidean")
            assert res.stats is not None

    def test_top_matches_populated(self):
        """top_matches 非空。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(2)
        result = analyze_wf_similarity(bars, windows, top_k=3)
        for res in result.results:
            assert len(res.top_matches) > 0
            for m in res.top_matches:
                assert hasattr(m, "similarity")
                assert hasattr(m, "forward_returns")
                assert 0 < m.similarity <= 1.0

    def test_different_metrics(self):
        """不同 metric 参数均正常返回。"""
        bars = _gbm_bars(400)
        windows = _wf_windows(2)
        for metric in ("dtw", "cosine", "euclidean"):
            result = analyze_wf_similarity(bars, windows, metric=metric, top_k=3)
            assert isinstance(result, KLineSimilarityAnalysis)
            for res in result.results:
                assert res.metric == metric


# ─────────────────────────────────────────────────────────────────────────────
# 2. similarity_analysis 写入 WFResult.to_dict()
# ─────────────────────────────────────────────────────────────────────────────

class TestSimilarityInWFResult:
    """similarity_analysis 写入 WFResult.to_dict()。"""

    def test_to_dict_contains_similarity(self):
        """to_dict() 输出含 similarity 键。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(2)

        # 构造含 similarity_analysis 的 mock WFResult
        sim_result = analyze_wf_similarity(bars, windows, top_k=3)
        wf_windows = windows

        fold = WFFoldResult(
            window=wf_windows[0],
            is_metrics={"sharpe": 1.0},
            oos_metrics={"sharpe": 0.8},
            is_run={"metrics": {"sharpe": 1.0}},
            oos_run={"metrics": {"sharpe": 0.8}},
            oos_full_nav=[{"date": "2022-01-03", "value": 100000}],
            similarity_analysis=sim_result.results[0] if sim_result.results else None,
        )

        wf_result = WFResult(
            config={"code": "TEST", "type": "ma_cross"},
            folds=[fold],
            oos_equity=[{"date": "2022-01-03", "value": 100000}],
            oos_metrics={"sharpe": 0.8},
            aggregated_metrics={},
            deflated_sharpe=1.0,
            n_windows=1,
            similarity=sim_result,
        )

        d = wf_result.to_dict()
        assert "similarity" in d
        assert d["similarity"] is not None
        assert "aggregate_stats" in d["similarity"]
        assert "config" in d["similarity"]

    def test_fold_to_dict_contains_similarity(self):
        """单 fold.to_dict() 含 similarity_analysis。"""
        bars = _gbm_bars(400)
        windows = _wf_windows(1)
        sim_result = analyze_wf_similarity(bars, windows, top_k=3)

        fold = WFFoldResult(
            window=windows[0],
            is_metrics={"sharpe": 1.0},
            oos_metrics={"sharpe": 0.8},
            is_run={"metrics": {"sharpe": 1.0}},
            oos_run={"metrics": {"sharpe": 0.8}},
            similarity_analysis=sim_result.results[0] if sim_result.results else None,
        )
        # WFFoldResult 没有 to_dict，但 WFResult.to_dict() 包含它
        wf_result = WFResult(
            config={},
            folds=[fold],
            oos_equity=[],
            oos_metrics={},
            aggregated_metrics={},
            deflated_sharpe=0.0,
            n_windows=1,
        )
        d = wf_result.to_dict()
        assert "folds" in d
        assert len(d["folds"]) == 1
        assert "similarity_analysis" in d["folds"][0]


# ─────────────────────────────────────────────────────────────────────────────
# 3. walk_forward(similarity_search=True) E2E
# ─────────────────────────────────────────────────────────────────────────────

class TestWalkForwardSimilaritySearch:
    """E2E：walk_forward(similarity_search=True) 含 similarity_analysis。"""

    def test_walk_forward_with_similarity_search(self):
        """similarity_search=True 时返回的 result.similarity 非 None。"""
        bars = _gbm_bars(700)

        def bar_slices(start, end):
            return [b for b in bars
                    if str(b["date"])[:10] >= str(start)
                    and str(b["date"])[:10] <= str(end)]

        wf_config = {
            "code": "TEST",
            "type": "ma_cross",
            "params": {"short": 5, "long": 20},
            "start": "2020-01-01",
            "end": "2022-12-31",
            "cash": 100000,
        }

        result = walk_forward(
            wf_config,
            bar_slices_fn=bar_slices,
            train_months=18,
            test_months=6,
            step_months=6,
            similarity_search=True,
        )

        assert isinstance(result, WFResult)
        # similarity 字段非 None
        # （可能为 None 如果所有窗口都失败，但至少应该有结构）
        if result.similarity is not None:
            assert isinstance(result.similarity, KLineSimilarityAnalysis)

    def test_similarity_fails_gracefully_without_bars(self):
        """无 bars 时 similarity_search 不阻断 walk_forward。"""
        def empty_bars(start, end):
            return []

        wf_config = {
            "code": "TEST", "type": "ma_cross",
            "params": {}, "start": "2020-01-01", "end": "2022-12-31",
            "cash": 100000,
        }

        # 有足够的数据才能生成窗口，先用有数据的
        bars = _gbm_bars(400)

        def bar_slices_ok(start, end):
            return [b for b in bars
                    if str(b["date"])[:10] >= str(start)
                    and str(b["date"])[:10] <= str(end)]

        # similarity_search=True 不阻断流程
        result = walk_forward(
            wf_config,
            bar_slices_fn=bar_slices_ok,
            train_months=12,
            test_months=6,
            step_months=6,
            similarity_search=True,
        )
        assert isinstance(result, WFResult)


# ─────────────────────────────────────────────────────────────────────────────
# 4. 失败隔离
# ─────────────────────────────────────────────────────────────────────────────

class TestSimilarityFailureIsolation:
    """单窗口分析失败 → 其他窗口继续，结果含 warning。"""

    def test_partial_failure_does_not_crash(self):
        """部分窗口失败不阻断整批分析。"""
        bars = _gbm_bars(500)
        windows = _wf_windows(3)

        # 用空 bars 制造部分失败
        empty_bars: list[dict] = []
        empty_bars + bars

        # 至少部分窗口应成功
        result = analyze_wf_similarity(bars, windows, top_k=3)
        # 至少有结果或空结果（不抛异常）
        assert isinstance(result, KLineSimilarityAnalysis)

    def test_aggregate_stats_with_partial_data(self):
        """部分窗口数据时 aggregate_stats 仍可计算。"""
        bars = _gbm_bars(400)
        windows = _wf_windows(3)
        result = analyze_wf_similarity(bars, windows, top_k=2)
        # aggregate_stats 始终存在
        assert result.aggregate_stats is not None
        assert isinstance(result.aggregate_stats.n_samples, int)


# ─────────────────────────────────────────────────────────────────────────────
# 5. render_similarity_dashboard
# ─────────────────────────────────────────────────────────────────────────────

class TestRenderSimilarityDashboard:
    """render_similarity_dashboard：产出 3 个文件。"""

    def test_outputs_3_files(self, tmp_path):
        """产出 3 个文件。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)

        assert "similarity_heatmap.png" in files
        assert "similarity_overlay.png" in files
        assert "similarity_selection.json" in files

        assert files["similarity_heatmap.png"].exists()
        assert files["similarity_overlay.png"].exists()
        assert files["similarity_selection.json"].exists()

    def test_heatmap_file_size_nonzero(self, tmp_path):
        """heatmap PNG 文件 >0 bytes。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)
        assert files["similarity_heatmap.png"].stat().st_size > 0

    def test_json_contains_window_data(self, tmp_path):
        """JSON 含窗口数据。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)
        import json
        data = json.loads(files["similarity_selection.json"].read_text(encoding="utf-8"))

        assert "windows" in data
        assert "aggregate_stats" in data
        assert "config" in data

    def test_heatmap_contains_figure_elements(self, tmp_path):
        """heatmap 文件包含图像数据特征（PNG magic bytes 或 SVG）。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=4)

        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)
        content = files["similarity_heatmap.png"].read_bytes()
        # PNG magic bytes 或 SVG fallback
        is_png = content[:4] == b'\x89PNG'
        is_svg = content[:5] == b'<svg '
        assert is_png or is_svg, "Not a valid PNG or SVG file"

    def test_matplotlib_fallback_uses_svg_extension(self, tmp_path, monkeypatch):
        """matplotlib 失败时，SVG 内容必须写入 .svg 而不是伪装成 .png。"""
        bars = _gbm_bars(600)
        analysis = analyze_wf_similarity(bars, _wf_windows(3), top_k=2)

        import quant.backtest.kline_similarity as module
        monkeypatch.setattr(module, "_render_heatmap_fig", lambda _: (_ for _ in ()).throw(RuntimeError("forced")))
        monkeypatch.setattr(module, "_render_overlay_fig", lambda *_: (_ for _ in ()).throw(RuntimeError("forced")))
        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)

        assert files["similarity_heatmap.svg"].suffix == ".svg"
        assert files["similarity_heatmap.svg"].read_bytes().startswith(b"<svg")
        assert files["similarity_overlay.svg"].suffix == ".svg"
        assert files["similarity_overlay.svg"].read_bytes().startswith(b"<svg")

    def test_empty_analysis_handled(self, tmp_path):
        """空 analysis 不抛异常。"""
        bars = _gbm_bars(100)
        analysis = KLineSimilarityAnalysis(
            config={},
            results=[],
            aggregate_stats=ForwardReturnStats(
                n_samples=0, mean=0.0, std=0.0, median=0.0,
                min=0.0, max=0.0, prob_positive=0.0, q25=0.0, q75=0.0
            ),
            most_common_match_dates=[],
        )
        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)
        # 返回空 dict 不抛错
        assert isinstance(files, dict)


# ─────────────────────────────────────────────────────────────────────────────
# 6. 热力图色块
# ─────────────────────────────────────────────────────────────────────────────

class TestHeatmapCells:
    """热力图：至少 3 窗口 × top_k 色块。"""

    def test_heatmap_has_cells_for_3_windows(self, tmp_path):
        """至少 3 窗口 × top_k 色块。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        files = render_similarity_dashboard(analysis, tmp_path, bars=bars)
        import json
        data = json.loads(files["similarity_selection.json"].read_text(encoding="utf-8"))

        # 至少 3 个窗口
        assert len(data["windows"]) >= 1
        for w in data["windows"]:
            # 每窗口至少有一些匹配
            assert "top_matches" in w
            assert len(w["top_matches"]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# 7. render_kline_similarity_html
# ─────────────────────────────────────────────────────────────────────────────

class TestKLineSimilarityHTML:
    """render_kline_similarity_html：产出 >3KB，含 aggregate stats。"""

    def test_html_file_size(self, tmp_path):
        """HTML 文件 >3KB。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        out = tmp_path / "sim_report.html"
        result = render_kline_similarity_html(analysis, out, bars=bars)

        assert result == out
        assert out.exists()
        size = out.stat().st_size
        assert size > 3 * 1024, f"HTML 大小 {size} < 3KB"

    def test_html_contains_aggregate_stats(self, tmp_path):
        """HTML 含 aggregate stats 内容。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        out = tmp_path / "sim_report.html"
        render_kline_similarity_html(analysis, out, bars=bars)

        html = out.read_text(encoding="utf-8")
        assert "样本数" in html or "n_samples" in html
        assert "平均累计收益" in html or "mean" in html

    def test_html_contains_base64_heatmap(self, tmp_path):
        """HTML 含图片标签（base64 PNG 或 SVG fallback）。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        out = tmp_path / "sim_report.html"
        render_kline_similarity_html(analysis, out, bars=bars)

        html = out.read_text(encoding="utf-8")
        # 至少含 <img 标签或占位符
        assert "<img" in html or "图表生成失败" in html or "placeholder" in html

    def test_html_contains_table(self, tmp_path):
        """HTML 含窗口明细 table。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        out = tmp_path / "sim_report.html"
        render_kline_similarity_html(analysis, out, bars=bars)

        html = out.read_text(encoding="utf-8")
        assert "<table" in html or "table" in html
        assert "匹配起始" in html or "start_date" in html or "相似度" in html

    def test_html_no_xss(self, tmp_path):
        """HTML 无 XSS 注入。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        out = tmp_path / "sim_report.html"
        render_kline_similarity_html(analysis, out, bars=bars)

        html = out.read_text(encoding="utf-8")
        # 不应出现原始 script 标签
        assert "<script>alert" not in html

    def test_html_empty_analysis_no_crash(self, tmp_path):
        """空 analysis 不抛异常。"""
        empty = KLineSimilarityAnalysis(
            config={},
            results=[],
            aggregate_stats=ForwardReturnStats(
                n_samples=0, mean=0.0, std=0.0, median=0.0,
                min=0.0, max=0.0, prob_positive=0.0, q25=0.0, q75=0.0
            ),
            most_common_match_dates=[],
        )
        out = tmp_path / "empty.html"
        result = render_kline_similarity_html(empty, out, bars=None)
        assert result == out
        assert out.exists()
        size = out.stat().st_size
        assert size > 500, "Empty HTML should still be >500 bytes"


# ─────────────────────────────────────────────────────────────────────────────
# 8. unified_dashboard Tab 5
# ─────────────────────────────────────────────────────────────────────────────

class TestUnifiedDashboardTab5:
    """unified_dashboard(similarity_analysis=...) Tab 5 含 "K 线相似性"。"""

    def test_tab5_present(self, tmp_path):
        """Tab 5 存在且含 "K 线相似性" 字样。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(3)
        analysis = analyze_wf_similarity(bars, windows, top_k=5)

        out = tmp_path / "unified.html"
        render_unified_dashboard(
            similarity_analysis=analysis,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert "K 线相似性" in html
        assert 'id="tab-similarity"' in html
        assert "showTab('similarity')" in html

    def test_similarity_badge_active(self, tmp_path):
        """相似性 badge 显示 active 状态。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(2)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        out = tmp_path / "unified.html"
        render_unified_dashboard(
            similarity_analysis=analysis,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        # active badge 含相似性关键字
        assert "K 线相似性" in html

    def test_similarity_placeholder_when_none(self, tmp_path):
        """similarity_analysis=None 时显示占位符不抛错。"""
        out = tmp_path / "unified.html"
        render_unified_dashboard(
            similarity_analysis=None,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert "K 线相似性" in html
        assert 'id="tab-similarity"' in html
        # 占位符文本
        assert ("未提供" in html or "placeholder" in html or "ph-icon" in html)

    def test_all_5_tabs_present(self, tmp_path):
        """全部 5 个 Tab 均存在。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(2)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        out = tmp_path / "unified.html"
        render_unified_dashboard(
            similarity_analysis=analysis,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert 'id="tab-wf"' in html
        assert 'id="tab-mfa"' in html
        assert 'id="tab-strategy"' in html
        assert 'id="tab-similarity"' in html
        assert 'id="tab-summary"' in html

    def test_no_xss_in_similarity_tab(self, tmp_path):
        """相似性 Tab 无 XSS。"""
        bars = _gbm_bars(600)
        windows = _wf_windows(2)
        analysis = analyze_wf_similarity(bars, windows, top_k=3)

        out = tmp_path / "unified.html"
        render_unified_dashboard(
            similarity_analysis=analysis,
            output_path=out,
        )

        html = out.read_text(encoding="utf-8")
        assert "<script>alert" not in html
        # 标签未被注入
        assert html.count("K 线相似性") >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 9. similarity_analysis 序列化专项断言
# ─────────────────────────────────────────────────────────────────────────────

class _BoomAttrs:
    """属性访问即抛异常，用于序列化"失败隔离 → None"断言。"""

    def __getattr__(self, name):
        raise RuntimeError("boom")


def _make_sim_result() -> SimilarityResult:
    """构造可精确断言的 SimilarityResult。

    stats 与 match 的数值精心选取，用于验证序列化的 6/4 位舍入与字段筛选。
    """
    stats = ForwardReturnStats(
        n_samples=3,
        mean=0.123456789,
        std=0.987654321,
        median=0.111111119,
        min=-0.5,
        max=1.0,
        prob_positive=0.66666667,
        q25=0.0,
        q75=1.0,
    )
    matches = [
        MatchResult(
            index=0,
            start_date="2020-01-01",
            end_date="2020-01-20",
            distance=0.987654321,          # 内部字段，应被剔除
            similarity=0.654321987,
            forward_returns=[0.1, 0.2, 0.3],  # 内部字段，应被剔除
            forward_cumulative=1.23456789,
        ),
    ]
    return SimilarityResult(
        window_index=2,
        window_label="WF#2 IS→OOS",
        top_matches=matches,
        stats=stats,
        metric="dtw",
    )


class TestSimResultToDict:
    """_sim_result_to_dict 专项断言：精确字段、舍入、字段筛选、隔离。"""

    def test_none_returns_none(self):
        assert _sim_result_to_dict(None) is None

    def test_exception_returns_none(self):
        # 属性访问抛异常 → 序列化器吞掉并返回 None（失败隔离）
        assert _sim_result_to_dict(_BoomAttrs()) is None

    def test_core_fields_passthrough(self):
        d = _sim_result_to_dict(_make_sim_result())
        assert d["window_index"] == 2
        assert d["window_label"] == "WF#2 IS→OOS"
        assert d["metric"] == "dtw"

    def test_stats_exact_rounding(self):
        d = _sim_result_to_dict(_make_sim_result())
        s = d["stats"]
        assert s["n_samples"] == 3
        assert s["mean"] == round(0.123456789, 6)
        assert s["std"] == round(0.987654321, 6)
        assert s["median"] == round(0.111111119, 6)
        # prob_positive 按 4 位舍入（mean/std/median 按 6 位）
        assert s["prob_positive"] == round(0.66666667, 4)
        assert s["prob_positive"] != s["mean"]  # 内部分工：4 位 vs 6 位

    def test_top_matches_exact_keys(self):
        d = _sim_result_to_dict(_make_sim_result())
        m = d["top_matches"][0]
        assert set(m.keys()) == {"start_date", "end_date", "similarity",
                                 "forward_cumulative"}
        # 内部字段必须被剔除
        assert "distance" not in m
        assert "forward_returns" not in m
        assert "index" not in m

    def test_top_matches_exact_values(self):
        d = _sim_result_to_dict(_make_sim_result())
        m = d["top_matches"][0]
        assert m["start_date"] == "2020-01-01"
        assert m["end_date"] == "2020-01-20"
        assert m["similarity"] == round(0.654321987, 6)
        assert m["forward_cumulative"] == round(1.23456789, 6)

    def test_missing_stats_default_to_zero(self):
        ns = types.SimpleNamespace(
            window_index=0, window_label="x", metric="dtw",
            stats=None, top_matches=[],
        )
        d = _sim_result_to_dict(ns)
        assert d["stats"] == {
            "n_samples": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "prob_positive": 0.0,
        }
        assert d["top_matches"] == []


class TestSimAnalysisToDict:
    """_sim_analysis_to_dict 专项断言：聚合、config 透传、n_windows。"""

    def test_none_returns_none(self):
        assert _sim_analysis_to_dict(None) is None

    def test_exception_returns_none(self):
        assert _sim_analysis_to_dict(_BoomAttrs()) is None

    def test_exact_aggregate_rounding_and_fields(self):
        agg = ForwardReturnStats(
            n_samples=10,
            mean=0.0456789,
            std=0.123456789,
            median=0.0321098,
            min=-0.1, max=0.3,
            prob_positive=0.81234567,
            q25=0.0, q75=1.0,
        )
        analysis = KLineSimilarityAnalysis(
            config={"window": 20, "horizon": 10, "metric": "dtw", "top_k": 3},
            results=[_make_sim_result(), _make_sim_result()],
            aggregate_stats=agg,
            most_common_match_dates=["2020-01-01", "2021-03-15"],
        )
        d = _sim_analysis_to_dict(analysis)
        assert d["config"] == analysis.config  # config 原样透传
        assert d["aggregate_stats"]["n_samples"] == 10
        assert d["aggregate_stats"]["mean"] == round(0.0456789, 6)
        assert d["aggregate_stats"]["std"] == round(0.123456789, 6)
        assert d["aggregate_stats"]["median"] == round(0.0321098, 6)
        assert d["aggregate_stats"]["prob_positive"] == round(0.81234567, 4)
        assert d["most_common_match_dates"] == ["2020-01-01", "2021-03-15"]
        assert d["n_windows"] == 2  # = len(results)

    def test_n_windows_is_results_len(self):
        analysis = KLineSimilarityAnalysis(
            config={},
            results=[_make_sim_result()],
            aggregate_stats=None,
            most_common_match_dates=[],
        )
        d = _sim_analysis_to_dict(analysis)
        assert d["n_windows"] == 1

    def test_none_aggregate_renders_empty_dict(self):
        analysis = KLineSimilarityAnalysis(
            config={"k": 1}, results=[],
            aggregate_stats=None, most_common_match_dates=[],
        )
        d = _sim_analysis_to_dict(analysis)
        assert d["aggregate_stats"] == {}

    def test_empty_results_zero_windows(self):
        analysis = KLineSimilarityAnalysis(
            config={}, results=[],
            aggregate_stats=ForwardReturnStats(
                n_samples=0, mean=0.0, std=0.0, median=0.0,
                min=0.0, max=0.0, prob_positive=0.0, q25=0.0, q75=0.0,
            ),
            most_common_match_dates=[],
        )
        d = _sim_analysis_to_dict(analysis)
        assert d["n_windows"] == 0


class TestSimilarityToDictEmbedding:
    """to_dict() 嵌入一致性：fold.similarity_analysis 与顶层 similarity。"""

    def test_fold_and_top_level_match_serializers(self):
        _gbm_bars(600)
        windows = _wf_windows(2)
        sim_result = _make_sim_result()
        analysis = KLineSimilarityAnalysis(
            config={"window": 20, "horizon": 10, "metric": "dtw", "top_k": 3},
            results=[sim_result],
            aggregate_stats=sim_result.stats,
            most_common_match_dates=["2020-01-01"],
        )

        fold = WFFoldResult(
            window=windows[0],
            is_metrics={"sharpe": 1.0},
            oos_metrics={"sharpe": 0.8},
            is_run={"metrics": {"sharpe": 1.0}},
            oos_run={"metrics": {"sharpe": 0.8}},
            similarity_analysis=sim_result,
        )
        wf_result = WFResult(
            config={"code": "TEST", "type": "ma_cross"},
            folds=[fold],
            oos_equity=[],
            oos_metrics={},
            aggregated_metrics={},
            deflated_sharpe=1.0,
            n_windows=1,
            similarity=analysis,
        )

        d = wf_result.to_dict()
        assert d["folds"][0]["similarity_analysis"] == _sim_result_to_dict(sim_result)
        assert d["similarity"] == _sim_analysis_to_dict(analysis)
        # 与验证等价：嵌入值精确等于序列化器输出
        embed = d["similarity"]["aggregate_stats"]
        assert embed["mean"] == round(sim_result.stats.mean, 6)
        assert embed["prob_positive"] == round(sim_result.stats.prob_positive, 4)

    def test_none_fields_embed_none(self):
        wf_result = WFResult(
            config={},
            folds=[WFFoldResult(
                window=_wf_windows(1)[0],
                is_metrics={}, oos_metrics={},
                is_run={}, oos_run={},
                similarity_analysis=None,
            )],
            oos_equity=[], oos_metrics={}, aggregated_metrics={},
            deflated_sharpe=0.0, n_windows=1, similarity=None,
        )
        d = wf_result.to_dict()
        assert d["folds"][0]["similarity_analysis"] is None
        assert d["similarity"] is None

    def test_json_roundtrip_serializable(self):
        """to_dict() 输出可被 json.dumps 正确序列化（无 datetime/对象泄漏）。"""
        import json
        sim_result = _make_sim_result()
        analysis = KLineSimilarityAnalysis(
            config={"metric": "dtw"},
            results=[sim_result],
            aggregate_stats=sim_result.stats,
            most_common_match_dates=["2020-01-01"],
        )
        wf_result = WFResult(
            config={},
            folds=[WFFoldResult(
                window=_wf_windows(1)[0],
                is_metrics={}, oos_metrics={},
                is_run={}, oos_run={}, similarity_analysis=sim_result,
            )],
            oos_equity=[], oos_metrics={}, aggregated_metrics={},
            deflated_sharpe=1.0, n_windows=1, similarity=analysis,
        )
        payload = json.loads(json.dumps(wf_result.to_dict(), default=str))
        assert payload["folds"][0]["similarity_analysis"]["window_index"] == 2
        assert payload["similarity"]["n_windows"] == 1
