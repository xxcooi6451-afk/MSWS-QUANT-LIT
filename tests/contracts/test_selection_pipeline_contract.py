"""选股 → 组合交接契约（plan 2.2：`quant/selection` 此前无契约引用）。

只断言**跨模块边界**，不重复 tests/quant/selection 的单元测试：

1. 选股器输出的权重必须能直接被组合层 `build_targets` 消化（A 股整手、不超资金）；
2. A 股交易性筛查在**构造之前**剔除停牌/ST，且原因可审计；
3. `constructor_method="optimizer"` 缺协方差时**明确报错**，不得静默退回 TopN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.target_position import build_targets
from quant.selection import (
    SelectorConfig,
    StockSelector,
    SymbolSnapshot,
    TradabilityRules,
    create_selector,
)

# 这些因子只需要 close/volume，便于用最小合成面板跑真实流水线。
FACTORS = ("amihud_20", "boll_pos_20", "macd", "ma_ratio_5_20")
CASH = 1_000_000.0


def _panel(n_dates: int = 90, n_assets: int = 12, seed: int = 5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_dates, freq="D")
    cols = [f"S{i:02d}" for i in range(n_assets)]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 1, (n_dates, n_assets)), axis=0),
        index=dates,
        columns=cols,
    )
    volume = pd.DataFrame(
        np.abs(rng.normal(1e6, 1e5, (n_dates, n_assets))), index=dates, columns=cols
    )
    return {"close": close, "volume": volume}, cols, close


def test_selector_weights_are_consumable_by_the_portfolio_layer():
    panel, cols, close = _panel()
    selector = create_selector(factor_ids=list(FACTORS), top_n=5, max_weight=0.4)

    result = selector.select(universe=cols, panel=panel)

    assert result.targets
    assert set(result.targets) <= set(cols)
    assert all(weight >= 0.0 for weight in result.targets.values())
    assert sum(result.targets.values()) == pytest.approx(1.0, abs=1e-9)

    # 交接：选股权重 → A 股整手目标股数
    last_close = {symbol: float(close[symbol].iloc[-1]) for symbol in result.targets}
    targets = build_targets(result.targets, last_close, CASH)

    assert set(targets) == set(result.targets)
    assert all(qty % 100 == 0 for qty in targets.values())
    spent = sum(qty * last_close[symbol] for symbol, qty in targets.items())
    assert spent <= CASH + 1e-6


def test_tradability_screen_rejects_paused_and_st_before_construction():
    panel, cols, close = _panel()
    selector = StockSelector(
        SelectorConfig(
            factor_ids=list(FACTORS),
            top_n=5,
            max_weight=0.4,
            # 关闭与合成数据无关的两项，只验证停牌/ST
            tradability=TradabilityRules(min_amount=None, min_listing_days=None),
        )
    )
    snapshots = {
        symbol: SymbolSnapshot(close=float(close[symbol].iloc[-1])) for symbol in cols
    }
    snapshots[cols[0]] = SymbolSnapshot(close=1.0, paused=True)
    snapshots[cols[1]] = SymbolSnapshot(name="ST 测试", close=1.0)

    result = selector.select(universe=cols, panel=panel, snapshots=snapshots)

    assert cols[0] not in result.targets
    assert cols[1] not in result.targets
    summary = result.metadata["tradability"]
    assert summary["kept"] == len(cols) - 2
    assert summary["paused"] == 1
    assert summary["st"] == 1


def test_optimizer_constructor_never_silently_falls_back_to_topn():
    panel, cols, _ = _panel()
    selector = create_selector(
        factor_ids=list(FACTORS), top_n=5, constructor_method="optimizer"
    )

    with pytest.raises(ValueError):
        # 没有协方差就不能解均值方差：必须报错，而不是悄悄退回 TopN 等权
        selector.select(universe=cols, panel=panel)
