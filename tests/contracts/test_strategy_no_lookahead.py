"""全部 12 个策略的「无前视」契约测试（审计第 4 轮 1.1 覆盖缺口的落地）。

契约：对任意截断点 k，用 bars[0..k] 计算出的信号必须等于用全量 bars
计算出的 signals[k]——即信号 i 只允许依赖 bars[0..i]。

策略清单（audit_round8 META-4 实测）：legacy 5 + P0 7 = 12 个。
截断对比法：全量计算一次，再在各截断点重算，逐点比对。
"""
from __future__ import annotations

import numpy as np
import pytest

from quant.backtest.strategy import get_strategy_engine

STRATEGIES = [
    "ma_cross", "macd", "rsi", "kdj", "boll",          # legacy
    "dual_ma", "macd_zero", "breakout", "turtle",      # P0 trend
    "boll_squeeze", "rsi_oversold", "pe_band",         # P0 mean_reversion
]


def _make_bars(n: int = 300, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    close = 20 + np.cumsum(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.2, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    bars = []
    for i in range(n):
        bars.append({
            "date": "2023-%02d-%02d" % (1 + i // 28, 1 + i % 28),
            "open": round(float(open_[i]), 4),
            "high": round(float(high[i]), 4),
            "low": round(float(low[i]), 4),
            "close": round(float(close[i]), 4),
            "volume": float(volume[i]),
            "pe": round(float(15 + rng.normal(0, 2)), 4),
        })
    return bars


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_lookahead(name):
    bars = _make_bars()
    engine = get_strategy_engine()
    full = engine.generate(bars, name, {})
    assert len(full) == len(bars), f"{name}: 信号长度 {len(full)} != bars 长度"

    n = len(bars)
    cut_points = sorted({n // 4, n // 2, 3 * n // 4, n - 5, n - 1})
    for k in cut_points:
        trunc = engine.generate(bars[:k + 1], name, {})
        assert len(trunc) == k + 1
        # 强契约：整个前缀都必须一致（不只截断点本身）
        assert trunc == full[:k + 1], (
            f"{name}: 截断到 {k} 后前缀与全量计算不一致 → 存在前视引用"
        )
