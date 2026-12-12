"""契约：策略有效性验证门禁（阶段 5）。"""
from __future__ import annotations

import numpy as np
import pytest

from quant.backtest.strategy_validation import (
    ValidationThresholds,
    require_valid,
    validate_strategy,
)
from quant.exceptions import ConfigurationError


def _rising_bars(n: int = 600, *, seed: int = 3, volume: float | None = None):
    rng = np.random.default_rng(seed)
    price = 100.0
    rows = []
    for i in range(n):
        price *= (1 + 0.001 + rng.normal(0, 0.005))
        bar = {"date": f"2026-{i:05d}", "open": price, "high": price * 1.01,
               "low": price * 0.99, "close": price, "available": True}
        if volume is not None:
            bar["volume"] = volume
        rows.append(bar)
    return rows


def _always_long(bars, params):
    out = [0] * len(bars)
    out[0] = 1
    return out


def _no_signal(bars, params):
    """从不建仓 → 样本外夏普恒为 0，必然触发 oos_sharpe 门禁。"""
    return [0] * len(bars)


GRID = ({"n": 5}, {"n": 20})


def test_validation_requires_enough_bars():
    with pytest.raises(ConfigurationError):
        validate_strategy(_rising_bars(100), signals=_always_long,
                          param_grid=GRID, train_bars=250, test_bars=60)


def test_validation_rejects_empty_grid():
    with pytest.raises(ConfigurationError):
        validate_strategy(_rising_bars(), signals=_always_long,
                          param_grid=(), train_bars=250, test_bars=60)


def test_validation_report_has_all_checks():
    report = validate_strategy(_rising_bars(), signals=_always_long,
                               param_grid=GRID, train_bars=250, test_bars=60)

    names = {c.name for c in report.checks}
    assert names == {"oos_sharpe", "is_oos_degradation", "dsr_probability",
                     "param_dispersion", "cost_resilience", "capacity"}
    assert report.folds >= 1
    payload = report.to_dict()
    assert payload["folds"] == report.folds
    assert len(payload["checks"]) == 6
    assert isinstance(payload["passed"], bool)


def test_validation_passes_for_persistent_trend():
    report = validate_strategy(
        _rising_bars(volume=1_000_000), signals=_always_long, param_grid=GRID,
        train_bars=250, test_bars=60)

    assert report.passed, report.to_dict()
    assert report.failures == ()


def test_validation_rejects_noise_strategy():
    report = validate_strategy(_rising_bars(), signals=_no_signal,
                               param_grid=GRID, train_bars=250, test_bars=60)

    assert report.passed is False
    assert any(c.name == "oos_sharpe" for c in report.failures)


def test_capacity_skipped_without_volume():
    report = validate_strategy(_rising_bars(), signals=_always_long,
                               param_grid=GRID, train_bars=250, test_bars=60)

    capacity = next(c for c in report.checks if c.name == "capacity")
    assert capacity.passed is True
    assert capacity.value is None
    assert "跳过" in capacity.detail


def test_capacity_estimated_from_volume():
    report = validate_strategy(_rising_bars(volume=1_000_000),
                               signals=_always_long, param_grid=GRID,
                               train_bars=250, test_bars=60)

    capacity = next(c for c in report.checks if c.name == "capacity")
    assert capacity.value is not None and capacity.value > 0


def test_high_cost_breaks_resilience_check():
    """把单边成本抬到夸张水平，成本韧性检查必须失败。"""
    strict = ValidationThresholds(cost_rate=0.05, min_cost_resilience=0.9)
    bars = _rising_bars()

    def _flip_often(bars_, params):
        return [1 if i % 4 < 2 else -1 for i in range(len(bars_))]

    report = validate_strategy(bars, signals=_flip_often, param_grid=GRID,
                               thresholds=strict, train_bars=250, test_bars=60)

    resilience = next(c for c in report.checks if c.name == "cost_resilience")
    assert resilience.passed is False


def test_require_valid_passes_for_validated_strategy():
    report = validate_strategy(_rising_bars(), signals=_always_long,
                               param_grid=GRID, train_bars=250, test_bars=60)
    assert report.passed

    require_valid(report)          # 不抛异常即通过


def test_require_valid_rejects_and_lists_reasons():
    report = validate_strategy(_rising_bars(), signals=_no_signal,
                               param_grid=GRID, train_bars=250, test_bars=60)

    with pytest.raises(ConfigurationError) as excinfo:
        require_valid(report)

    assert "拒绝入库" in str(excinfo.value)
    assert "oos_sharpe" in str(excinfo.value)


def test_validation_report_dump_is_archivable(tmp_path):
    report = validate_strategy(_rising_bars(), signals=_always_long,
                               param_grid=GRID, train_bars=250, test_bars=60)

    path = report.dump(tmp_path / "validation.json")

    import json
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["folds"] == report.folds
    assert len(payload["checks"]) == 6
    assert payload["n_trials"] == report.n_trials
