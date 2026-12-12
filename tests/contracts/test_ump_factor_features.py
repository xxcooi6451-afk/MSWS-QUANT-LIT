"""契约：把 212 因子库接入 UMP 裁判特征源。"""
from __future__ import annotations

import numpy as np
import pytest

from quant.exceptions import ConfigurationError
from quant.ump.dataset import TradeSample
from quant.ump.factor_features import (
    build_factor_feature_table,
    build_factor_panel,
    compute_factor_series,
    select_discriminative_factors,
)


def _bars(n: int = 120, *, seed: int = 7, with_volume: bool = True):
    rng = np.random.default_rng(seed)
    price = 100.0
    rows = []
    for i in range(n):
        price *= (1 + 0.001 + rng.normal(0, 0.008))
        bar = {"date": f"2026-{i:05d}", "open": price * 0.999,
               "high": price * 1.01, "low": price * 0.99, "close": price,
               "available": True}
        if with_volume:
            bar["volume"] = 1_000_000 + i
        rows.append(bar)
    return rows


def test_build_factor_panel_shape_and_amount():
    bars = _bars(30)

    panel = build_factor_panel(bars, symbol="AAA")

    assert set(panel) >= {"close", "volume", "amount", "high", "low", "open"}
    assert list(panel["close"].columns) == ["AAA"]
    assert len(panel["close"]) == 30
    # amount 由 close*volume 兜底生成
    assert panel["amount"].iloc[-1, 0] == pytest.approx(
        panel["close"].iloc[-1, 0] * panel["volume"].iloc[-1, 0])


def test_build_factor_panel_requires_close():
    with pytest.raises(ConfigurationError):
        build_factor_panel([{"date": "d0", "open": 1.0}])


def test_compute_factor_series_matches_mom20_definition():
    bars = _bars(120)

    series = compute_factor_series(bars, ["mom_20"])

    assert "mom_20" in series
    closes = [b["close"] for b in bars]
    expected = closes[-1] / closes[-21] - 1.0
    assert series["mom_20"][-1] == pytest.approx(expected)


def test_compute_factor_series_skips_unavailable_factors():
    bars = _bars(60)          # 无基本面列

    series = compute_factor_series(bars, ["mom_20", "not_a_factor", "accruals"])

    assert "mom_20" in series
    assert "not_a_factor" not in series
    assert "accruals" not in series      # 缺基本面输入 → 跳过而非报错


def test_factor_feature_table_covers_every_bar():
    bars_map = {"AAA": _bars(40)}

    table = build_factor_feature_table(bars_map, ["mom_20"])

    assert len(table) == 40
    last = table[("AAA", bars_map["AAA"][-1]["date"])]
    assert "f_mom_20" in last


def _sample(index: int, *, signal: float, label: int) -> TradeSample:
    return TradeSample("AAA", f"e{index}", f"x{index}",
                       {"f_signal": signal, "f_noise": 0.0},
                       pnl=100.0 if label else -100.0, label=label)


def test_select_discriminative_factors_ranks_separating_feature_first():
    samples = []
    for i in range(60):
        good = (i % 2 == 0)
        samples.append(_sample(i, signal=0.1 if good else 3.0,
                               label=1 if good else 0))

    selected = select_discriminative_factors(samples, top_k=1)

    assert selected == ["signal"]
    # 常量特征（无组间差异）不应进入候选
    assert select_discriminative_factors(samples) == ["signal"]


def test_select_discriminative_factors_validates_top_k():
    with pytest.raises(ConfigurationError):
        select_discriminative_factors([_sample(0, signal=1.0, label=1)],
                                      top_k=0)


def test_select_returns_empty_when_no_factor_features():
    samples = [TradeSample("AAA", "e0", "x0", {"gap_up_days": 1.0}, 1.0, 1)]

    assert select_discriminative_factors(samples) == []


# ── 端到端：因子库特征 → 裁判规则 ────────────────────────────────────────

def _regime_bars_with_entries():
    """前半段低波动、后半段高波动；每 10 根入场一次、持 5 根。"""
    rng = np.random.default_rng(21)
    price = 100.0
    bars = []
    for i in range(400):
        amp = 0.002 if i < 200 else 0.03
        price *= (1 + 0.0005 + amp * rng.normal())
        bars.append({"date": f"2026-{i:05d}", "open": price * 0.999,
                     "high": price * (1 + amp), "low": price * (1 - amp),
                     "close": price, "available": True,
                     "volume": 1_000_000 + i})
    entry = [0] * len(bars)
    exit_ = [0] * len(bars)
    for i in range(60, len(bars) - 6, 10):
        entry[i] = 1
        exit_[i + 5] = -1
    return bars, entry, exit_


def test_factor_features_feed_referee_end_to_end():
    """因子库特征能一路走到裁判规则：高波动区入场被拦。"""
    from quant.ump.dataset import merge_feature_tables, round_trip_samples
    from quant.ump.edge import EdgeJudge, EdgeRuleConfig
    from quant.ump.features import extract_features

    bars, entry, exit_ = _regime_bars_with_entries()
    bars_map = {"AAA": bars}
    base = {
        (sid, bar["date"]): extract_features(bs, i)
        for sid, bs in bars_map.items() for i, bar in enumerate(bs)
    }
    factor_table = build_factor_feature_table(bars_map, ["vol_20", "mom_20"])
    merged = merge_feature_tables(base, factor_table)

    trades = []
    for i, sig in enumerate(entry):
        if sig == 1:
            trades.append({"security_id": "AAA", "date": bars[i]["date"],
                           "side": "buy", "qty": 100, "price": bars[i]["close"],
                           "fee": 0.0, "entry_factor": "A"})
        if exit_[i] == -1:
            trades.append({"security_id": "AAA", "date": bars[i]["date"],
                           "side": "sell", "qty": 100, "price": bars[i]["close"],
                           "fee": 0.0, "exit_factor": "x"})
    samples = round_trip_samples(trades, merged)

    assert samples, "应构造出回合样本"
    selected = select_discriminative_factors(samples, top_k=3)
    assert "vol_20" in selected, selected

    judge = EdgeJudge.learn(
        samples,
        [EdgeRuleConfig(feature="f_vol_20", direction="above",
                        target_bad_ratio=0.6, min_support=3)],
        threshold=0.5,
    )
    assert judge.rules, "高波动入场应能被学成拦截规则"
