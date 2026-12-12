"""契约：walk-forward 下的「自适应 vs 静态最优」对比。"""
from __future__ import annotations

import numpy as np
import pytest

from quant.backtest.strategies.adapters import volatility_adaptive_params
from quant.backtest.strategies.trend.dual_ma import signals as dual_ma
from quant.backtest.walk_forward_adaptive import (
    compare_adaptive_vs_static,
    signals_to_nav,
)
from quant.exceptions import ConfigurationError


def _alternating_regime_bars(blocks: int = 4, size: int = 120) -> list[dict]:
    """低波动/高波动交替的长序列，逼迫静态参数在两种市况间妥协。"""
    rows: list[dict] = []
    price = 100.0
    for i in range(blocks * size):
        high_vol = (i // size) % 2 == 1
        amp = 0.02 if high_vol else 0.001
        price *= (1 + 0.002 + amp * np.sin(i * 0.7))
        rows.append({
            "date": f"2026-{i:05d}",
            "open": price,
            "high": price * (1 + amp),
            "low": price * (1 - amp),
            "close": price,
            "available": True,
        })
    return rows


GRID = ({"short": 5, "long": 20}, {"short": 20, "long": 60})


def test_signals_to_nav_tracks_long_flat_equity():
    bars = [{"date": "d0", "close": 10.0}, {"date": "d1", "close": 11.0},
            {"date": "d2", "close": 12.0}]

    nav = signals_to_nav(bars, [1, 0, -1])

    assert nav[0]["value"] == pytest.approx(1.0)
    assert nav[2]["value"] == pytest.approx(1.2)   # 10 → 12


def test_compare_requires_enough_bars():
    bars = _alternating_regime_bars(blocks=1, size=30)

    with pytest.raises(ConfigurationError):
        compare_adaptive_vs_static(bars, signals=dual_ma, param_grid=GRID,
                                   adapt=volatility_adaptive_params(),
                                   train_bars=250, test_bars=60)


def test_compare_rejects_empty_grid():
    bars = _alternating_regime_bars()

    with pytest.raises(ConfigurationError):
        compare_adaptive_vs_static(bars, signals=dual_ma, param_grid=(),
                                   adapt=volatility_adaptive_params(),
                                   train_bars=100, test_bars=60)


def test_compare_produces_folds_and_exercises_adaptive_path():
    bars = _alternating_regime_bars()

    report = compare_adaptive_vs_static(
        bars, signals=dual_ma, param_grid=GRID,
        adapt=volatility_adaptive_params(lookback=10, threshold=0.01),
        train_bars=180, test_bars=120, min_history=30)

    assert len(report.folds) >= 2, "应至少切出两个滚动窗口"
    assert all(f.best_static_params in [dict(g) for g in GRID]
               for f in report.folds)
    assert 0.0 <= report.adaptive_win_rate <= 1.0
    # 自适应路径确实生效：至少一个窗口与静态结果不同
    assert any(f.static_metric != f.adaptive_metric for f in report.folds)


def test_comparison_has_no_lookahead():
    """改动某个窗口之后的未来数据，该窗口之前的对比结果必须不变。"""
    bars = _alternating_regime_bars()
    adapt = volatility_adaptive_params(lookback=10, threshold=0.01)
    kwargs = {"signals": dual_ma, "param_grid": GRID, "adapt": adapt,
                  "train_bars": 180, "test_bars": 120, "min_history": 30}

    baseline = compare_adaptive_vs_static(bars, **kwargs)

    mutated = [dict(b) for b in bars]
    cut = 180 + 120                    # 第一个窗口的 OOS 结束
    for i in range(cut, len(mutated)):
        mutated[i]["close"] *= 1.5
    after = compare_adaptive_vs_static(mutated, **kwargs)

    assert baseline.folds[0] == after.folds[0]
