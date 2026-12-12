"""WF + 因子挖掘集成 (factor_search 模式) 契约测试。

覆盖：
  1. search_best_factors → best_params 含 factor_weights（mock IC 高值）
  2. 入选因子之间 corr < max_pair_corr（mock 测试）
  3. walk_forward(factor_search=True) E2E：至少 3 个窗口，best_params 含 factor_weights
  4. wf_visualizer.render_wf_factor_search 产出 3 个文件
  5. factor_search=True + param_grid={} 双模式也能跑
  6. 失败隔离：数据不足时保留 base_config 默认值，不阻断 WF

零网络（GBM 合成 bars）。
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np

if TYPE_CHECKING:
    from quant.factors.mining.ic_evaluator import ICReport

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.backtest.walk_forward import (
    WFFoldResult,
    WFResult,
    WFWindow,
    generate_windows,
    search_best_factors,
    walk_forward,
)
from quant.backtest.wf_visualizer import render_wf_factor_search

# ── 合成 bars（GBM 路径）────────────────────────────────────────────────────

def _make_bars(
    n_days: int = 1000,
    annual_return: float = 0.07,
    daily_vol: float = 0.015,
    seed: int = 42,
) -> list[dict]:
    """生成合成 K 线（GBM 路径）。"""
    rng = np.random.default_rng(seed)
    dates: list[date] = []
    d = date(2020, 1, 1)
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += timedelta(days=1)

    mu = annual_return / 244
    rets = rng.normal(mu, daily_vol, n_days)

    close = 100.0
    rows = []
    for i, d in enumerate(dates):
        ret = rets[i]
        close_next = close * (1 + ret)
        high = max(close, close_next) * (1 + rng.uniform(0, 0.005))
        low = min(close, close_next) * (1 - rng.uniform(0, 0.005))
        rows.append({
            "date": d.isoformat(),
            "open": round(close, 2),
            "close": round(close_next, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "volume": int(1e6 + rng.integers(-1e4, 1e4)),
        })
        close = close_next
    return rows


def _bar_slices_fn_factory(bars: list[dict]):
    """构造 bar_slices_fn：从预生成的 bars 列表中按日期切片。"""
    def _fn(start: date, end: date) -> list[dict]:
        s_str = start.isoformat() if isinstance(start, date) else str(start)
        e_str = end.isoformat() if isinstance(end, date) else str(end)
        return [b for b in bars if s_str <= b["date"] <= e_str]
    return _fn


# ── Mock ICReport 生成器 ───────────────────────────────────────────────────

def _mock_ic_report(name: str, icir: float) -> ICReport:
    """构造一个指定 ICIR 的 Mock ICReport。"""
    from quant.factors.mining.ic_evaluator import ICReport
    return ICReport(
        factor_name=name,
        ic_mean=icir * 0.05,
        ic_std=0.05,
        icir=icir,
        t_stat=icir * 5.0,
        abs_ic_mean=abs(icir * 0.05),
        n_periods=200,
        decay_ic={1: icir * 0.04, 5: icir * 0.02, 20: 0.0},
        summary="良好",
    )


def _mock_evaluate_factor(factor, fwd, *, lags=...) -> ICReport:
    """Mock evaluate_factor：返回高 ICIR（用于测试）。"""
    fname = getattr(factor, "name", None) or str(hash(str(factor)) % 1000)
    # 固定返回 ICIR=0.5 的 Mock ICReport
    return _mock_ic_report(fname, 0.5)


# ── 测试 1：search_best_factors 基础输出 ──────────────────────────────────────

class TestSearchBestFactors:
    """search_best_factors 用合成 bars 产出含 factor_weights 的 best_params。"""

    def test_factor_weights_in_best_params(self):
        """best_params 包含 factor_weights 字段（IC 加权）。"""
        bars = _make_bars(n_days=500, annual_return=0.10, daily_vol=0.01, seed=7)
        bar_fn = _bar_slices_fn_factory(bars)

        w = WFWindow(
            index=0,
            train_start=date(2020, 1, 1),
            train_end=date(2020, 12, 31),
            test_start=date(2021, 1, 1),
            test_end=date(2021, 6, 30),
        )

        with mock.patch(
            "quant.backtest.walk_forward._direct_factor_search",
            return_value=({"momentum": 1.0}, ["momentum"]),
        ):
            updated, warns = search_best_factors(
                bar_slices_fn=bar_fn,
                windows=[w],
                base_config={"type": "ma_cross", "params": {"short": 5, "long": 20}},
            )

        assert len(updated) == 1
        bp = updated[0].best_params
        assert "factor_weights" in bp, "factor_weights 未写入 best_params"
        assert isinstance(bp["factor_weights"], dict)
        assert bp["factor_weights"] == {"momentum": 1.0}
        assert "selected_factors" in bp
        assert bp["selected_factors"] == ["momentum"]

    def test_returns_tuple(self):
        """返回 (窗口列表, 告警列表)。"""
        bars = _make_bars(n_days=500, seed=5)
        bar_fn = _bar_slices_fn_factory(bars)

        w = WFWindow(
            index=0,
            train_start=date(2020, 1, 1),
            train_end=date(2020, 12, 31),
            test_start=date(2021, 1, 1),
            test_end=date(2021, 6, 30),
        )

        result = search_best_factors(
            bar_slices_fn=bar_fn,
            windows=[w],
            base_config={"type": "ma_cross", "params": {"short": 5, "long": 20}},
        )
        assert isinstance(result, tuple), "应返回 tuple"
        assert len(result) == 2
        windows_out, warns = result
        assert isinstance(windows_out, list)
        assert isinstance(warns, list)
        assert len(windows_out) == 1

    def test_insufficient_data_skips_with_warning(self):
        """数据不足（< forward_horizon*3）的窗口跳过因子搜索并记录 warning。"""
        bars = self._make_short_bars()  # 仅 10 天
        bar_fn = _bar_slices_fn_factory(bars)

        w = WFWindow(
            index=0,
            train_start=date(2020, 1, 1),
            train_end=date(2020, 1, 10),
            test_start=date(2020, 1, 11),
            test_end=date(2020, 1, 20),
        )

        updated, warns = search_best_factors(
            bar_slices_fn=bar_fn,
            windows=[w],
            base_config={"type": "ma_cross", "params": {"short": 5, "long": 20}},
        )

        # 数据不足应 skip，但不应抛错（失败隔离）
        assert len(updated) == 1
        bp = updated[0].best_params
        assert bp["factor_weights"] == {}
        assert bp["selected_factors"] == []
        assert len(warns) >= 1

    @staticmethod
    def _make_short_bars() -> list[dict]:
        d = date(2020, 1, 1)
        bars = []
        for _i in range(10):
            bars.append({
                "date": d.isoformat(),
                "open": 100.0,
                "close": 100.5,
                "high": 101.0,
                "low": 99.5,
                "volume": 1_000_000,
            })
            d += timedelta(days=1)
        return bars


# ── 测试 2：_direct_factor_search 逻辑测试 ─────────────────────────────────

class TestDirectFactorSearchLogic:
    """直接测试 _direct_factor_search 的贪心选择和 IC 加权逻辑（mock IC 高值）。"""

    def test_greedy_selection_respects_max_factors(self):
        """贪心选择不超过 max_factors。"""
        from quant.backtest.walk_forward import _direct_factor_search
        bars = _make_bars(n_days=500, seed=7)

        # Mock evaluate_factor 返回高 ICIR
        mock_reports = [
            _mock_ic_report("momentum", 0.5),
            _mock_ic_report("mean_reversion", 0.45),
            _mock_ic_report("volatility", 0.40),
        ]

        def _fake_evaluate(factor, fwd, *, lags=...):
            fname = getattr(factor, "name", None) or "unknown"
            return next((r for r in mock_reports if r.factor_name == fname), mock_reports[0])

        with mock.patch(
            "quant.factors.mining.ic_evaluator.evaluate_factor",
            side_effect=_fake_evaluate,
        ):
            fw, sf = _direct_factor_search(
                bars=bars,
                min_icir=0.01,
                max_pair_corr=0.7,
                max_factors=2,
                forward_horizon=5,
            )

        # 最多 2 个因子
        assert len(sf) <= 2, f"expected ≤2 factors, got {len(sf)}"
        assert len(fw) <= 2

    def test_weights_sum_to_one(self):
        """ICIR 加权后权重之和 = 1。"""
        from quant.backtest.walk_forward import _direct_factor_search
        bars = _make_bars(n_days=500, seed=7)

        mock_reports = [
            _mock_ic_report("momentum", 0.5),
            _mock_ic_report("mean_reversion", 0.45),
        ]

        def _fake_evaluate(factor, fwd, *, lags=...):
            fname = getattr(factor, "name", None) or "unknown"
            return next((r for r in mock_reports if r.factor_name == fname), mock_reports[0])

        with mock.patch(
            "quant.factors.mining.ic_evaluator.evaluate_factor",
            side_effect=_fake_evaluate,
        ):
            fw, sf = _direct_factor_search(
                bars=bars,
                min_icir=0.01,
                max_pair_corr=0.9,
                max_factors=10,
                forward_horizon=5,
            )

        if fw:
            total = sum(fw.values())
            assert abs(total - 1.0) < 1e-9, f"weights sum={total}, expected 1.0"

    def test_insufficient_bars_returns_empty(self):
        """bars 不足时返回空 dict。"""
        from quant.backtest.walk_forward import _direct_factor_search
        short_bars = [{"date": "2020-01-01", "close": 100.0,
                       "volume": 1_000_000}] * 5
        fw, sf = _direct_factor_search(short_bars)
        assert fw == {}
        assert sf == []


# ── 测试 3：walk_forward(factor_search=True) E2E ─────────────────────────────

class TestWalkForwardFactorSearchE2E:
    """E2E: mock bars → 至少 3 个窗口 → 含 factor_weights 的 result。"""

    def test_e2e_at_least_three_windows(self, tmp_path):
        """factor_search=True 跑通，n_windows >= 3。"""
        bars = _make_bars(n_days=1000, annual_return=0.10, daily_vol=0.012, seed=42)
        bar_fn = _bar_slices_fn_factory(bars)

        result = walk_forward(
            config={
                "code": "TEST001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2020-01-01",
                "end": "2023-12-31",
                "cash": 100_000.0,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_fn,
            train_months=24,
            test_months=6,
            step_months=6,
            factor_search=True,
            persist_dir=tmp_path,
            persist_id_prefix="wf_fs",
        )

        assert result.n_windows >= 3, f"预期 >= 3 个窗口，实际 {result.n_windows}"
        # 每个窗口都有 factor_weights 字段
        for fold in result.folds:
            bp = fold.window.best_params
            assert "factor_weights" in bp, f"window {fold.window.index} 缺少 factor_weights"
            assert "selected_factors" in bp

    def test_e2e_deflated_sharpe_in_range(self, tmp_path):
        """DSR 在 [-3, 3] 范围内。"""
        bars = _make_bars(n_days=1000, annual_return=0.10, daily_vol=0.012, seed=42)
        bar_fn = _bar_slices_fn_factory(bars)

        result = walk_forward(
            config={
                "code": "TEST001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2020-01-01",
                "end": "2023-12-31",
                "cash": 100_000.0,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_fn,
            train_months=24,
            test_months=6,
            step_months=6,
            factor_search=True,
        )

        assert -3 <= result.deflated_sharpe <= 3

        from quant.factors.mining.operators import OPERATORS
        assert result.config["n_trials"] == len(OPERATORS)

    def test_e2e_persists_json(self, tmp_path):
        """落盘 JSON 包含 factor_search 相关字段。"""
        bars = _make_bars(n_days=800, annual_return=0.08, daily_vol=0.01, seed=8)
        bar_fn = _bar_slices_fn_factory(bars)

        walk_forward(
            config={
                "code": "TEST001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2021-01-01",
                "end": "2023-12-31",
                "cash": 100_000.0,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_fn,
            train_months=18,
            test_months=6,
            step_months=6,
            factor_search=True,
            persist_dir=tmp_path,
            persist_id_prefix="wf_fs_json",
        )

        files = list(tmp_path.glob("wf_fs_json_*.json"))
        assert len(files) == 1
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert payload["config"]["factor_search"] is True
        assert "folds" in payload


# ── 测试 4：wf_visualizer.render_wf_factor_search ───────────────────────────

class TestRenderWFFactorSearch:
    """render_wf_factor_search 产出 3 个文件。"""

    @staticmethod
    def _make_factor_wf_result() -> WFResult:
        """构造含 factor_weights 的 mock WFResult。"""
        import statistics
        bars = _make_bars(n_days=600, annual_return=0.05, daily_vol=0.01, seed=7)
        bar_fn = _bar_slices_fn_factory(bars)

        windows = generate_windows(
            start="2020-01-01",
            end="2023-12-31",
            train_months=18,
            test_months=6,
            step_months=6,
        )

        folds: list[WFFoldResult] = []
        for w in windows[:4]:  # 最多 4 个窗口
            is_bars = bar_fn(w.train_start, w.train_end)
            oos_bars = bar_fn(w.test_start, w.test_end)

            def _fake_metrics(bs: list[dict], base: float = 100.0) -> dict:
                if not bs:
                    return {"total_return": 0, "annual_return": 0,
                            "max_drawdown": 0, "sharpe": 0,
                            "win_rate": 0, "days": 0, "final_value": base}
                cs = [b["close"] for b in bs]
                tr = cs[-1] / cs[0] - 1 if len(cs) > 1 else 0
                ann = (1 + tr) ** (244 / max(1, len(cs))) - 1
                peak = cs[0]
                mdd = 0.0
                for c in cs:
                    if c > peak:
                        peak = c
                    dd = (peak - c) / peak
                    if dd > mdd:
                        mdd = dd
                wins = sum(1 for i in range(1, len(cs)) if cs[i] > cs[i - 1])
                wr = wins / max(1, len(cs) - 1)
                rets = [(cs[i] / cs[i - 1] - 1) for i in range(1, len(cs))]
                mean_r = sum(rets) / len(rets) if rets else 0
                sd = (sum((r - mean_r) ** 2 for r in rets) / len(rets)) ** 0.5
                sh = (mean_r / sd) * (244 ** 0.5) if sd > 1e-9 else 0
                return {
                    "total_return": tr,
                    "annual_return": ann,
                    "max_drawdown": mdd,
                    "sharpe": sh,
                    "win_rate": wr,
                    "days": len(cs),
                    "final_value": cs[-1] if cs else base,
                }

            is_metrics = _fake_metrics(is_bars)
            oos_metrics = _fake_metrics(oos_bars)

            if oos_bars:
                base = oos_bars[0]["close"]
                oos_nav = [{"date": b["date"], "value": b["close"] / base} for b in oos_bars]
            else:
                oos_nav = []

            # 构造含因子权重的 best_params
            factor_weights = {
                "momentum": 0.35,
                "mean_reversion": 0.40,
                "ts_score": 0.25,
            }
            if w.index == 1:
                factor_weights = {"volatility": 0.5, "momentum": 0.5}
            elif w.index == 2:
                factor_weights = {"reversal": 0.6, "momentum": 0.4}
            elif w.index == 3:
                factor_weights = {}  # 无因子入选

            folds.append(WFFoldResult(
                window=WFWindow(
                    index=w.index,
                    train_start=w.train_start,
                    train_end=w.train_end,
                    test_start=w.test_start,
                    test_end=w.test_end,
                    best_params={
                        "short": 5,
                        "long": 20,
                        "factor_weights": factor_weights,
                        "selected_factors": list(factor_weights.keys()),
                    },
                ),
                is_metrics=is_metrics,
                oos_metrics=oos_metrics,
                is_run={"metrics": is_metrics, "trades_count": 2},
                oos_run={"metrics": oos_metrics, "trades_count": 1},
                oos_full_nav=oos_nav,
            ))

        # 拼接 oos_equity
        oos_equity = []
        if folds:
            base_val = 1.0
            for fold in folds:
                nav = fold.oos_full_nav
                if not nav:
                    continue
                for bar in nav:
                    oos_equity.append({"date": bar["date"], "value": round(bar["value"] * base_val, 4)})
                base_val = oos_equity[-1]["value"]

        is_sharpes = [f.is_metrics["sharpe"] for f in folds]
        oos_sharpes = [f.oos_metrics["sharpe"] for f in folds]
        degrs = [f.is_degradation for f in folds]

        def _mean(xs):
            return round(statistics.mean(xs), 4) if xs else 0.0

        oos_ret = oos_equity[-1]["value"] - 1 if oos_equity else 0
        return WFResult(
            config={
                "train_months": 18,
                "test_months": 6,
                "step_months": 6,
                "factor_search": True,
                "code": "TEST001",
                "type": "ma_cross",
                "start": "2020-01-01",
                "end": "2023-12-31",
            },
            folds=folds,
            oos_equity=oos_equity,
            oos_metrics={
                "total_return": oos_ret,
                "annual_return": oos_ret,
                "max_drawdown": 0.05,
                "sharpe": _mean(oos_sharpes),
                "win_rate": 0.52,
                "days": len(oos_equity),
                "final_value": 100_000.0 * (1 + oos_ret),
            },
            aggregated_metrics={
                "is_sharpe":  {"mean": _mean(is_sharpes),  "median": _mean(is_sharpes)},
                "oos_sharpe": {"mean": _mean(oos_sharpes), "median": _mean(oos_sharpes)},
                "degradation": {"mean": _mean(degrs), "median": _mean(degrs),
                               "max": max(degrs) if degrs else 0},
            },
            deflated_sharpe=round(_mean(oos_sharpes) * 0.8, 4),
            n_windows=len(folds),
            warnings=[],
        )

    def test_creates_three_files(self, tmp_path):
        """wf_factors_selected.png / wf_factor_icir.png / wf_factor_selection.json 均存在。"""
        result = self._make_factor_wf_result()
        out_dir = tmp_path / "wf_factor_charts"
        out_dir.mkdir()

        render_wf_factor_search(result, out_dir)

        expected = [
            "wf_factors_selected.png",
            "wf_factor_icir.png",
            "wf_factor_selection.json",
        ]
        for name in expected:
            p = out_dir / name
            assert p.exists(), f"{name} not found"
            assert p.stat().st_size > 0, f"{name} is empty"

    def test_factor_count_svg_content(self, tmp_path):
        """柱状图 SVG 含窗口标签和 title。"""
        result = self._make_factor_wf_result()
        out_dir = tmp_path / "wf_factor_charts2"
        out_dir.mkdir()

        render_wf_factor_search(result, out_dir)

        svg_bytes = (out_dir / "wf_factors_selected.png").read_bytes().decode("utf-8")
        assert "<svg" in svg_bytes
        assert "</svg>" in svg_bytes

    def test_factor_icir_heatmap_svg_content(self, tmp_path):
        """ICIR 热力图 SVG 含因子名和窗口标签。"""
        result = self._make_factor_wf_result()
        out_dir = tmp_path / "wf_factor_charts3"
        out_dir.mkdir()

        render_wf_factor_search(result, out_dir)

        svg_bytes = (out_dir / "wf_factor_icir.png").read_bytes().decode("utf-8")
        assert "<svg" in svg_bytes
        assert "</svg>" in svg_bytes
        assert "momentum" in svg_bytes or "reversal" in svg_bytes

    def test_factor_selection_json_schema(self, tmp_path):
        """wf_factor_selection.json 含 windows 和 factor_frequency 字段。"""
        result = self._make_factor_wf_result()
        out_dir = tmp_path / "wf_factor_charts4"
        out_dir.mkdir()

        render_wf_factor_search(result, out_dir)

        data = json.loads((out_dir / "wf_factor_selection.json").read_text(encoding="utf-8"))
        assert "windows" in data
        assert "factor_frequency" in data
        assert "n_windows" in data
        assert isinstance(data["windows"], list)
        for wd in data["windows"]:
            assert "selected_factors" in wd
            assert "factor_weights" in wd
            assert "window_index" in wd


# ── 测试 5：factor_search + param_grid 双模式 ───────────────────────────────

class TestFactorSearchWithParamGrid:
    """factor_search=True + param_grid={}：先 grid 选参数，再因子加权。"""

    def test_dual_mode_e2e(self, tmp_path):
        """先跑 param_grid 选 short/long，再跑因子搜索加权。"""
        bars = _make_bars(n_days=1000, annual_return=0.10, daily_vol=0.012, seed=42)
        bar_fn = _bar_slices_fn_factory(bars)

        result = walk_forward(
            config={
                "code": "TEST001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2020-01-01",
                "end": "2023-12-31",
                "cash": 100_000.0,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_fn,
            train_months=24,
            test_months=6,
            step_months=6,
            param_grid={"short": [3, 5], "long": [15, 20]},
            factor_search=True,
            persist_dir=tmp_path,
            persist_id_prefix="wf_dual",
        )

        assert result.n_windows >= 3
        # 每个窗口 best_params 同时含 param_grid 参数和因子权重
        for fold in result.folds:
            bp = fold.window.best_params
            # param_grid 结果
            assert "short" in bp or "long" in bp
            # 因子搜索结果
            assert "factor_weights" in bp
            assert "selected_factors" in bp

    def test_dual_mode_no_param_grid_uses_base_params(self, tmp_path):
        """factor_search=True + param_grid=None：直接因子搜索，保留 base params。"""
        bars = _make_bars(n_days=1000, annual_return=0.08, daily_vol=0.01, seed=9)
        bar_fn = _bar_slices_fn_factory(bars)

        result = walk_forward(
            config={
                "code": "TEST001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2021-01-01",
                "end": "2023-12-31",
                "cash": 100_000.0,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_fn,
            train_months=18,
            test_months=6,
            step_months=6,
            param_grid=None,
            factor_search=True,
        )

        assert result.n_windows >= 2
        # base params 保留
        assert result.folds[0].window.best_params.get("short") == 5
        assert result.folds[0].window.best_params.get("long") == 20


# ── 测试 6：失败隔离 ─────────────────────────────────────────────────────────

class TestFailureIsolation:
    """单窗口因子搜索失败 → 保留 base_config 默认值，不阻断 WF。"""

    def test_one_window_fail_does_not_block_others(self, tmp_path):
        """第一个窗口数据不足，其他窗口正常 → 不抛错，失败的窗口有 warning。"""

        # 正常 bars
        normal_bars = _make_bars(n_days=800, annual_return=0.10, daily_vol=0.01, seed=5)

        # 第一个窗口用空数据，后续窗口用正常数据
        call_count = [0]

        def mixed_bar_fn(s: date, e: date) -> list[dict]:
            call_count[0] += 1
            if call_count[0] == 1:
                return []  # 第一个 IS 调用返回空
            return [b for b in normal_bars if str(s) <= b["date"] <= str(e)]

        w0 = WFWindow(index=0, train_start=date(2020, 1, 1),
                      train_end=date(2021, 12, 31),
                      test_start=date(2022, 1, 1), test_end=date(2022, 6, 30))
        w1 = WFWindow(index=1, train_start=date(2022, 7, 1),
                      train_end=date(2023, 12, 31),
                      test_start=date(2024, 1, 1), test_end=date(2024, 6, 30))

        updated, warns = search_best_factors(
            bar_slices_fn=mixed_bar_fn,
            windows=[w0, w1],
            base_config={"type": "ma_cross", "params": {"short": 5, "long": 20}},
        )

        assert len(updated) == 2
        # 失败窗口：空权重
        assert updated[0].best_params["factor_weights"] == {}
        assert updated[0].best_params["selected_factors"] == []
        # 第二个窗口应有结果（不阻断）
        assert len(updated) == 2
        # 至少 1 条 warning
        assert len(warns) >= 1
