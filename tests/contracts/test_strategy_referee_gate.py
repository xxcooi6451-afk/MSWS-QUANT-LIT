"""契约：策略 + 裁判的联合门禁（``referee_benefit``）。

策略单独过门禁、裁判单独过门禁，都不保证两者**合作后**样本外更好。
本文件验证：不传裁判时报告不变；传裁判时追加第 7 项，并且增益为负会被拦下。
"""
from __future__ import annotations

import pytest

from quant.backtest.strategy_validation import (
    ValidationThresholds,
    require_valid,
    validate_strategy,
)
from quant.exceptions import ConfigurationError

SEG = 30            # 每段的 bar 数（必须整除 train/test，窗口才对得齐）
TRAIN, TEST = 240, 60
GRID = ({"n": 1},)


def _segmented_bars(n: int = 600, *, up: float = 0.004, down: float = 0.004,
                    start: float = 100.0) -> list[dict]:
    """奇偶段交替：偶数段上涨、奇数段下跌。"""
    prices = [start]
    for i in range(1, n):
        rising = ((i - 1) // SEG) % 2 == 0
        prices.append(prices[-1] * (1 + (up if rising else -down)))
    return [{"date": f"2026-{i:05d}", "open": p, "high": p, "low": p,
             "close": p, "available": True} for i, p in enumerate(prices)]


def _segmented_signals(bars, params):
    """每段开始买入、段末卖出（上涨段赚、下跌段亏）。"""
    out = [0] * len(bars)
    for i in range(len(bars)):
        phase = i % SEG
        if phase == 0:
            out[i] = 1
        elif phase == SEG - 1:
            out[i] = -1
    return out


def _block_falling(index: int) -> bool:
    """拦掉下跌段（奇数段）的买入 → 应当改善样本外。"""
    return (index // SEG) % 2 == 1


def _block_rising(index: int) -> bool:
    """拦掉上涨段（偶数段）的买入 → 应当拖累样本外。"""
    return (index // SEG) % 2 == 0


def _validate(**extra):
    return validate_strategy(_segmented_bars(), signals=_segmented_signals,
                             param_grid=GRID, train_bars=TRAIN, test_bars=TEST,
                             **extra)


def test_referee_check_is_opt_in():
    """不传裁判时报告仍是原来的六项，形状与旧版一致。"""
    report = _validate()
    payload = report.to_dict()

    assert len(payload["checks"]) == 6
    assert all(c.name != "referee_benefit" for c in report.checks)


def test_referee_check_passes_when_blocking_helps():
    report = _validate(ump_block=_block_falling)

    check = next(c for c in report.checks if c.name == "referee_benefit")
    assert len(report.checks) == 7
    assert check.passed is True
    assert check.value > 0
    assert check.threshold == 0.0


def test_referee_check_fails_when_blocking_hurts():
    report = _validate(ump_block=_block_rising)

    check = next(c for c in report.checks if c.name == "referee_benefit")
    assert check.passed is False
    assert check.value < 0


def test_require_valid_names_the_referee_failure():
    report = _validate(ump_block=_block_rising)

    with pytest.raises(ConfigurationError) as excinfo:
        require_valid(report)

    assert "referee_benefit" in str(excinfo.value)


def test_referee_benefit_threshold_is_configurable():
    """把下限放宽到明显为负，同一结论即可转为通过。"""
    thresholds = ValidationThresholds(min_referee_benefit=-99.0)
    report = _validate(ump_block=_block_rising, thresholds=thresholds)

    check = next(c for c in report.checks if c.name == "referee_benefit")
    assert check.passed is True


def test_report_roundtrip_keeps_referee_check(tmp_path):
    report = _validate(ump_block=_block_falling)

    import json
    payload = json.loads(
        report.dump(tmp_path / "validation.json").read_text(encoding="utf-8"))

    names = [c["name"] for c in payload["checks"]]
    assert "referee_benefit" in names
    assert payload["passed"] == report.passed


# ── 真实裁判 → 信号层拦截器（make_signal_blocker）──────────────────────────

def _noisy_trend_bars(step: float, n: int = 80, wobble: float = 0.01,
                      start: float = 100.0) -> list[dict]:
    """整体按 ``step`` 走、叠加 ±``wobble`` 抖动（让波动特征有非零方差）。"""
    price = start
    rows = []
    for i in range(n):
        rows.append({"date": f"2026-{i:05d}", "open": price, "high": price,
                     "low": price, "close": price, "available": True})
        price *= (1 + step + (wobble if i % 2 else -wobble))
    return rows


def _trained_main():
    """训练一个「价格分位高 → 坏交易」的主裁。"""
    from quant.ump.dataset import TradeSample
    from quant.ump.main import UmpConfig, UmpMain

    samples = [
        TradeSample("AAA", f"d{i}", f"x{i}",
                    {"price_rank_20": 0.95 if (i % 2) else 0.05, "vol_5": 0.01},
                    pnl=-100.0 if (i % 2) else 100.0,
                    label=0 if (i % 2) else 1)
        for i in range(120)
    ]
    model = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    model.fit(samples)
    return model


def test_make_signal_blocker_follows_the_model():
    from quant.ump.integration import make_signal_blocker

    model = _trained_main()
    rising = _noisy_trend_bars(0.02)
    falling = _noisy_trend_bars(-0.02)
    last = len(rising) - 1

    block_up = make_signal_blocker(model, rising, security_id="AAA")
    block_down = make_signal_blocker(model, falling, security_id="AAA")

    assert block_up(last) is True     # 单调上行 → 价格分位高 → 裁判拦
    assert block_down(last) is False  # 单调下行 → 价格分位低 → 放行


def test_make_signal_blocker_uses_model_feature_config():
    from quant.ump.dataset import TradeSample
    from quant.ump.features import FeatureConfig
    from quant.ump.integration import make_signal_blocker
    from quant.ump.main import UmpConfig, UmpMain

    feature_config = FeatureConfig(
        price_rank_windows=(10,), vol_windows=(5,), ret_windows=(5,),
        gap_lookback=10,
    )
    samples = [
        TradeSample(
            "AAA", f"event-{i}", f"exit-{i}",
            {"price_rank_10": 0.05 if i % 2 == 0 else 0.95, "vol_5": 0.01},
            pnl=100.0 if i % 2 == 0 else -100.0,
            label=1 if i % 2 == 0 else 0,
        )
        for i in range(20)
    ]
    model = UmpMain(UmpConfig(
        n_components=2, bad_ratio_threshold=0.6,
        feature_config=feature_config,
    ))
    model.fit(samples)
    rising = _noisy_trend_bars(0.02)
    falling = _noisy_trend_bars(-0.02)
    last = len(rising) - 1

    block_up = make_signal_blocker(model, rising, security_id="AAA")
    block_down = make_signal_blocker(model, falling, security_id="AAA")

    assert block_up(last) is True
    assert block_down(last) is False


def test_make_signal_blocker_has_no_lookahead():
    from quant.ump.integration import make_signal_blocker

    model = _trained_main()
    bars = _noisy_trend_bars(0.02)
    index = 60

    before = make_signal_blocker(model, bars, security_id="AAA")(index)

    mutated = [dict(b) for b in bars]
    for i in range(index + 1, len(mutated)):
        mutated[i]["close"] *= 3.0
    after = make_signal_blocker(model, mutated, security_id="AAA")(index)

    assert before == after
