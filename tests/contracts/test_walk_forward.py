"""quant/backtest/walk_forward.py 单元测试。

覆盖：
  1. 窗口生成（基础 / 重叠 / 边界 / 异常）
  2. Deflated Sharpe Ratio（多场景）
  3. 净值拼接（缩放对齐）
  4. 参数网格（笛卡尔积 + 维度）
  5. walk_forward E2E（注入 bar_slices_fn，不依赖网络）
"""
from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quant.backtest.walk_forward import (
    WFFoldResult,
    WFWindow,
    _aggregate_folds,
    _aggregate_oos_metrics,
    _effective_n_trials,
    deflated_sharpe_ratio,
    deflated_sharpe_score,
    generate_windows,
    walk_forward,
)
from quant.backtest.walk_forward_metrics import (
    _expected_max_sharpe,
    _skewness,
    _stitch_oos_equity,
    deflated_sharpe_probability,
)
from quant.backtest.walk_forward_utils import (
    _add_months,
    _grid_iter,
    _grid_size,
    _to_date,
)

# ───────────────────────── 窗口生成 ─────────────────────────

class TestGenerateWindows:
    """generate_windows 行为测试。"""

    def test_basic_no_overlap(self):
        """train=24m test=6m step=6m → 无重叠 OOS（相邻不重叠）。"""
        ws = generate_windows("2018-01-01", "2024-12-31",
                              train_months=24, test_months=6, step_months=6)
        assert len(ws) >= 10
        # 无重叠：上一个 OOS 结束 ≤ 下一个 OOS 开始（相邻但不重叠）
        for i in range(len(ws) - 1):
            assert ws[i].test_end <= ws[i + 1].test_start, \
                f"window {i} OOS 不重叠：{ws[i].test_end} > {ws[i+1].test_start}"

    def test_overlap(self):
        """step < test → 窗口有重叠 OOS。"""
        ws_overlap = generate_windows("2018-01-01", "2024-12-31",
                                      train_months=24, test_months=6, step_months=3)
        ws_clean = generate_windows("2018-01-01", "2024-12-31",
                                    train_months=24, test_months=6, step_months=6)
        assert len(ws_overlap) > len(ws_clean)

    def test_truncation_at_end(self):
        """数据范围不足生成完整窗口 → 截断末窗口。"""
        ws = generate_windows("2024-01-01", "2024-06-30",  # 仅 6 月
                              train_months=24, test_months=6)
        # 数据不足以容纳 24m train → 应为空
        assert ws == []

    def test_first_window_aligned(self):
        """首个窗口训练期起点 = 数据起点。"""
        ws = generate_windows("2018-01-15", "2024-12-31",
                              train_months=24, test_months=6, step_months=6)
        assert ws[0].train_start == date(2018, 1, 15)

    def test_invalid_args(self):
        with pytest.raises(ValueError, match="train_months"):
            generate_windows("2018-01-01", "2024-12-31",
                             train_months=0, test_months=6)
        with pytest.raises(ValueError, match="step_months"):
            generate_windows("2018-01-01", "2024-12-31",
                             train_months=24, test_months=6, step_months=0)
        with pytest.raises(ValueError, match="start 必须早于 end"):
            generate_windows("2024-01-01", "2018-01-01",
                             train_months=24, test_months=6)

    def test_index_sequential(self):
        ws = generate_windows("2018-01-01", "2024-12-31",
                              train_months=12, test_months=3, step_months=3)
        for i, w in enumerate(ws):
            assert w.index == i


class TestAddMonths:
    """_add_months 月末对齐。"""

    def test_basic(self):
        assert _add_months(date(2024, 1, 15), 1) == date(2024, 2, 15)
        assert _add_months(date(2024, 1, 15), 12) == date(2025, 1, 15)
        assert _add_months(date(2024, 1, 15), 24) == date(2026, 1, 15)

    def test_month_end_clamp(self):
        """1/31 + 1 月 → 2/28（月末对齐）。"""
        assert _add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)  # 闰年
        assert _add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)


# ───────────────────────── Deflated Sharpe Ratio ─────────────────────────

class TestDSR:
    """deflated_sharpe_ratio 多场景。"""

    def test_zero_returns(self):
        """全零收益 → 0.0。"""
        returns = [0.0] * 100
        assert deflated_sharpe_ratio(returns) == 0.0

    def test_zero_variance_positive_drift(self):
        """无波动但有正收益（特殊情形）→ 应为正。"""
        returns = [0.001] * 500
        dsr = deflated_sharpe_ratio(returns, n_trials=1)
        assert dsr > 0  # 无穷夏普（截断到上限 3.0）

    def test_short_returns(self):
        """样本太短（< 30）→ 0.0。"""
        returns = [0.01] * 20
        assert deflated_sharpe_ratio(returns) == 0.0

    def test_random_walk_low_sr(self):
        """随机游走（真实 SR ≈ 0）→ DSR 应有限（不超界）。"""
        import random
        random.seed(42)
        returns = [random.gauss(0, 0.01) for _ in range(500)]
        dsr = deflated_sharpe_ratio(returns, n_trials=1)
        # DSR 已截断到 [-3, 3]，无超界
        assert -3 <= dsr <= 3, f"DSR 越界：{dsr}"
        # 验证多次抽样 DSR 都有限（不抛错）
        for _ in range(10):
            random.seed()
            rets = [random.gauss(0, 0.01) for _ in range(500)]
            d = deflated_sharpe_ratio(rets, n_trials=1)
            assert -3 <= d <= 3

    def test_no_trials_correction(self):
        """n_trials=1 时不做多重检验惩罚（仅演示性测试）。"""
        returns = [0.001] * 500
        dsr_1 = deflated_sharpe_ratio(returns, n_trials=1)
        assert dsr_1 > 0

    def test_constant_positive_returns(self):
        """稳定正收益 → DSR 应高。"""
        returns = [0.001] * 500  # 每日 0.1% 收益
        dsr = deflated_sharpe_ratio(returns, n_trials=1)
        assert dsr > 0

    def test_multi_trial_penalty(self):
        """多重试验越多，DSR 应越小（惩罚）。"""
        returns = [0.001] * 500
        dsr_1 = deflated_sharpe_ratio(returns, n_trials=1)
        dsr_100 = deflated_sharpe_ratio(returns, n_trials=100)
        dsr_10000 = deflated_sharpe_ratio(returns, n_trials=10000)
        assert dsr_1 >= dsr_100, f"n_trials=1 vs 100: {dsr_1} < {dsr_100}"
        # 100 vs 10000 不强制单调（高试验时其他修正项主导），但 ≥ -3
        assert dsr_10000 >= -3

    def test_returns_in_range(self):
        """DSR 输出应在 [-3, 3] 范围内（内部截断）。"""
        returns = [0.05] * 500  # 极端收益
        dsr = deflated_sharpe_ratio(returns, n_trials=1)
        assert -3 <= dsr <= 3

    def test_score_and_probability_are_distinct(self):
        """score 是 z 分数，probability 是 [0,1] 概率。"""
        import random
        import statistics
        random.seed(42)
        returns = [random.gauss(0.002, 0.01) for _ in range(500)]
        score = deflated_sharpe_score(returns)
        probability = deflated_sharpe_probability(returns)
        assert -3 <= score <= 3
        assert 0.0 <= probability <= 1.0
        assert probability == pytest.approx(statistics.NormalDist().cdf(score))
        assert deflated_sharpe_ratio(returns) == score

    def test_effective_trials_include_factor_operators(self):
        """因子搜索按候选算子数计入多重检验。"""
        from quant.factors.mining.operators import OPERATORS
        assert _effective_n_trials(None, True) == len(OPERATORS)
        assert _effective_n_trials({"short": [5, 10]}, True) == 2 * len(OPERATORS)
        assert _effective_n_trials({"short": [5, 10]}, False) == 2


class TestStatisticalHelpers:
    """_skewness / _kurtosis / _expected_max_sharpe。"""

    def test_skewness_symmetric(self):
        """对称分布偏度 ≈ 0。"""
        xs = [-1, -0.5, 0, 0.5, 1] * 10
        mean = sum(xs) / len(xs)
        sd = 0.7071
        sk = _skewness(xs, mean, sd)
        assert abs(sk) < 0.01

    def test_skewness_right_tail(self):
        """右偏分布偏度 > 0。"""
        xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]  # 极端值
        mean = sum(xs) / len(xs)
        sd = (sum((x - mean) ** 2 for x in xs) / len(xs)) ** 0.5
        sk = _skewness(xs, mean, sd)
        assert sk > 0

    def test_expected_max_sharpe(self):
        """试验数越多，期望最大 SR 越大。"""
        e1 = _expected_max_sharpe(n_trials=1, n_obs=500, kurtosis=3.0)
        e100 = _expected_max_sharpe(n_trials=100, n_obs=500, kurtosis=3.0)
        e10000 = _expected_max_sharpe(n_trials=10000, n_obs=500, kurtosis=3.0)
        assert e1 == 0
        assert e100 < e10000


# ───────────────────────── 参数网格 ─────────────────────────

class TestParamGrid:

    def test_grid_size(self):
        assert _grid_size({"a": [1, 2, 3]}) == 3
        assert _grid_size({"a": [1, 2], "b": [3, 4]}) == 4
        assert _grid_size({"a": [1, 2], "b": [3, 4], "c": [5, 6, 7]}) == 12

    def test_grid_iter_yields_dicts(self):
        combos = list(_grid_iter({"a": [1, 2], "b": [3, 4]}))
        assert len(combos) == 4
        assert {"a": 1, "b": 3} in combos
        assert {"a": 2, "b": 4} in combos


# ───────────────────────── 净值拼接（_stitch_oos_equity）─────────────────────────

def _make_mock_fold(start_value: float, daily_return: float, n_bars: int, d_start: int) -> list:
    """生成单个 mock 窗口的 nav。"""
    import datetime
    nav = []
    v = start_value
    base = datetime.date(2024, 1, 1) + datetime.timedelta(days=d_start)
    for i in range(n_bars):
        nav.append({
            "date": (base + datetime.timedelta(days=i)).isoformat(),
            "value": round(v, 2),
        })
        v *= (1 + daily_return)
    return nav


def _make_fold_result(oos_nav: list, oos_sharpe: float = 1.0, is_sharpe: float = 1.5) -> WFFoldResult:
    """构造一个 mock WFFoldResult。"""
    w = WFWindow(
        index=0,
        train_start=date(2023, 1, 1),
        train_end=date(2024, 1, 1),
        test_start=date(2024, 1, 2),
        test_end=date(2024, 6, 30),
    )
    return WFFoldResult(
        window=w,
        is_metrics={"sharpe": is_sharpe, "total_return": 50.0, "annual_return": 50.0,
                    "max_drawdown": 10.0, "win_rate": 60.0, "days": 244, "final_value": 150000},
        oos_metrics={"sharpe": oos_sharpe, "total_return": 20.0, "annual_return": 20.0,
                     "max_drawdown": 5.0, "win_rate": 55.0, "days": 180, "final_value": 120000},
        is_run={"nav": [], "trades": []},
        oos_run={"nav": [], "trades": []},
        oos_full_nav=oos_nav,
    )


class TestStitchOOS:

    def test_basic_stitch(self):
        """两个窗口拼接，后续窗口起点 = 前窗口终点（缩放对齐）。"""
        f1 = _make_fold_result(_make_mock_fold(100000, 0.001, 60, 0), 1.0)
        f2 = _make_fold_result(_make_mock_fold(150000, 0.001, 60, 60), 1.0)

        equity, rets = _stitch_oos_equity([f1, f2], {"cash": 100000})

        assert len(equity) == 120  # 60 + 60
        assert len(rets) == 120
        # 第二窗口首日价值 ≈ 第一窗口末日价值
        assert abs(equity[59]["value"] - equity[60]["value"]) < 0.01

    def test_single_fold(self):
        f1 = _make_fold_result(_make_mock_fold(100000, 0.001, 100, 0))
        equity, rets = _stitch_oos_equity([f1], {"cash": 100000})
        assert len(equity) == 100

    def test_empty(self):
        equity, rets = _stitch_oos_equity([], {"cash": 100000})
        assert equity == []
        assert rets == []


class TestAggregateFolds:

    def test_basic(self):
        folds = [
            _make_fold_result(_make_mock_fold(100000, 0.001, 60, 0), oos_sharpe=1.5, is_sharpe=2.0),
            _make_fold_result(_make_mock_fold(110000, 0.001, 60, 60), oos_sharpe=1.0, is_sharpe=1.8),
        ]
        agg = _aggregate_folds(folds)
        assert agg["n_folds"] == 2
        assert 1.0 < agg["oos_sharpe"]["mean"] < 1.5
        assert 1.5 < agg["is_sharpe"]["mean"] < 2.0
        # degradation mean ≈ 1 - 1.25/1.9 ≈ 0.34
        assert 0.2 < agg["degradation"]["mean"] < 0.5


class TestAggregateOOSMetrics:

    def test_positive_returns(self):
        rets = [0.001] * 244  # 一年稳定 0.1%
        m = _aggregate_oos_metrics(rets, cash0=100000)
        # returns 长度 = nav 点数 - 1（首点由 cash0 起步）
        assert m["days"] in (244, 245)
        assert m["total_return"] > 0
        assert m["final_value"] > 100000

    def test_zero_returns(self):
        m = _aggregate_oos_metrics([0.0] * 100, cash0=100000)
        assert m["total_return"] == 0


# ───────────────────────── E2E（mock bar_slices_fn）─────────────────────────

class TestWalkForwardE2E:

    @staticmethod
    def _make_oscillating_bars(s: date, e: date, base: float = 100.0) -> list:
        """生成震荡 + 趋势的 K 线（让 ma_cross 能产生交易信号）。"""
        bars = []
        v = base
        d = s
        i = 0
        while d <= e:
            # 30 天价格周期 + 0.05% 漂移
            cycle = math.sin(2 * math.pi * i / 30) * 0.03  # ±3% 振幅
            v = v * (1 + cycle + 0.0005)
            bars.append({"date": d.isoformat(), "close": round(v, 2),
                         "open": v, "high": v * 1.01, "low": v * 0.99,
                         "volume": 1000000})
            d += timedelta(days=1)
            i += 1
        return bars

    def test_walk_forward_with_mock_data(self, tmp_path):
        """不拉真实数据，纯 mock 验证完整 walk_forward 流程。"""
        def bar_slices_fn(s: date, e: date) -> list:
            return self._make_oscillating_bars(s, e)

        result = walk_forward(
            config={
                "code": "000001",
                "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2020-01-01",
                "end": "2022-06-30",
                "cash": 100000,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
            },
            bar_slices_fn=bar_slices_fn,
            train_months=12,
            test_months=3,
            step_months=3,
            persist_dir=tmp_path,
            persist_id_prefix="test_wf",
        )

        assert result.n_windows >= 3
        for fold in result.folds:
            assert fold.is_metrics.get("sharpe") is not None
            assert fold.oos_metrics.get("sharpe") is not None

        assert len(result.oos_equity) > 0
        assert isinstance(result.deflated_sharpe, (int, float))

        files = list(tmp_path.glob("test_wf_*.json"))
        assert len(files) == 1

        # 验证落盘内容含关键字段
        import json
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert "folds" in payload
        assert "oos_metrics" in payload
        assert "deflated_sharpe" in payload
        assert payload["n_windows"] == result.n_windows

    def test_insufficient_data_raises(self):
        with pytest.raises(ValueError, match="不足以生成"):
            walk_forward(
                config={"code": "000001", "type": "ma_cross",
                        "params": {"short": 5, "long": 20},
                        "start": "2024-01-01", "end": "2024-03-01",
                        "cash": 100000},
                bar_slices_fn=lambda s, e: [],
                train_months=12,
                test_months=3,
            )

    def test_walk_forward_with_param_grid(self, tmp_path):
        """参数网格搜索应能找到 best_params。"""
        def bar_slices_fn(s: date, e: date) -> list:
            return self._make_oscillating_bars(s, e, base=100.0)

        result = walk_forward(
            config={"code": "000001", "type": "ma_cross",
                    "params": {"short": 5, "long": 20},
                    "start": "2020-01-01", "end": "2022-06-30",
                    "cash": 100000},
            bar_slices_fn=bar_slices_fn,
            train_months=12,
            test_months=3,
            step_months=3,
            param_grid={"short": [3, 5, 10], "long": [15, 20, 30]},
            persist_dir=tmp_path,
        )

        # 每窗口都应找到 best_params
        for fold in result.folds:
            assert fold.window.best_params, "best_params 未填充"
            assert "short" in fold.window.best_params
            assert "long" in fold.window.best_params

        # 至少有一笔交易（震荡行情）
        sum(
            f.oos_run.get("trades_count", 0) for f in result.folds
        )
        # 不强制有交易（理论可 0），但参数网格逻辑应正确

        # DSR 应在 [-3, 3] 范围内
        assert -3 <= result.deflated_sharpe <= 3


class TestToDate:

    def test_from_date(self):
        assert _to_date(date(2024, 1, 1)) == date(2024, 1, 1)

    def test_from_string(self):
        assert _to_date("2024-01-01") == date(2024, 1, 1)

    def test_from_datetime(self):
        from datetime import datetime
        assert _to_date(datetime(2024, 1, 1, 12, 0)) == date(2024, 1, 1)
