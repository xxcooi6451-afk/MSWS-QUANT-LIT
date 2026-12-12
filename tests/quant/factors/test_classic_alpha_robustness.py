"""经典因子全量前视与异常行情边界测试。"""

import warnings

import numpy as np
import pandas as pd
import pytest

from quant.factors.alpha.classic import get_classic_registry


def _panel(periods: int = 80) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(20261121)
    dates = pd.date_range("2024-01-01", periods=periods, freq="B")
    columns = ["甲", "乙", "丙"]
    close = pd.DataFrame(
        30 + np.cumsum(rng.normal(0, 0.3, (periods, 3)), axis=0),
        index=dates,
        columns=columns,
    )
    open_ = close.shift(1) * (1 + rng.normal(0, 0.002, close.shape))
    open_.iloc[0] = close.iloc[0]
    high = pd.DataFrame(
        np.maximum(open_.to_numpy(), close.to_numpy()) * 1.005,
        index=dates,
        columns=columns,
    )
    low = pd.DataFrame(
        np.minimum(open_.to_numpy(), close.to_numpy()) * 0.995,
        index=dates,
        columns=columns,
    )
    volume = pd.DataFrame(
        rng.integers(10_000, 500_000, close.shape).astype(float),
        index=dates,
        columns=columns,
    )
    vwap = (open_ + high + low + close) / 4
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "vwap": vwap,
        "amount": vwap * volume / 10,
    }


def _failures_text(failures: dict[str, str]) -> str:
    details = "\n".join(
        f"{factor_id}: {error}" for factor_id, error in failures.items()
    )
    return f"{len(failures)} 个因子未通过边界契约：\n{details}"


def test_all_classic_factors_are_prefix_invariant():
    panel = _panel()
    prefix = {name: values.iloc[:55].copy() for name, values in panel.items()}
    failures = {}

    for factor in get_classic_registry().all():
        try:
            full = factor.compute(panel)
            truncated = factor.compute(prefix)
            pd.testing.assert_frame_equal(truncated, full.iloc[:55])
        except Exception as exc:
            failures[factor.id] = f"{type(exc).__name__}: {exc}"

    assert not failures, _failures_text(failures)

def _constant_panel() -> dict[str, pd.DataFrame]:
    panel = _panel()
    for name in ("open", "high", "low", "close", "vwap"):
        panel[name].iloc[:, :] = 30.0
    panel["volume"].iloc[:, :] = 1000.0
    panel["amount"].iloc[:, :] = 3000.0
    return panel


def _zero_volume_panel() -> dict[str, pd.DataFrame]:
    panel = _panel()
    panel["volume"].iloc[:, :] = 0.0
    panel["amount"].iloc[:, :] = 0.0
    return panel


def _suspended_panel() -> dict[str, pd.DataFrame]:
    panel = _panel()
    for values in panel.values():
        values.iloc[25:35, 1] = np.nan
    return panel


def _extreme_panel() -> dict[str, pd.DataFrame]:
    panel = _panel()
    for name in ("open", "high", "low", "close", "vwap"):
        panel[name].iloc[40, 0] = 0.0
        panel[name].iloc[41, 0] = 1e12
        panel[name].iloc[42, 0] = 1e-12
    panel["volume"].iloc[40:43, 0] = [0.0, 1e12, 1e-12]
    panel["amount"].iloc[40:43, 0] = [0.0, 1e12, 0.0]
    return panel


@pytest.mark.parametrize(
    "panel_factory",
    [_constant_panel, _zero_volume_panel, _suspended_panel, _extreme_panel],
    ids=["常数行情", "零成交量", "停牌缺失", "极端价格"],
)
def test_all_classic_factors_never_raise_or_emit_infinity(panel_factory):
    panel = panel_factory()
    failures = {}

    for factor in get_classic_registry().all():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                factor.compute(panel)
        except Exception as exc:
            failures[factor.id] = f"{type(exc).__name__}: {exc}"

    assert not failures, _failures_text(failures)
