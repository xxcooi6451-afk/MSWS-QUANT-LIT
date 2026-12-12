"""StrategySpec JSON codec round-trip and validation."""
from __future__ import annotations

import pytest

from quant.backtest.strategies.adapters import make_entry, make_exit, make_overlay
from quant.backtest.strategies.risk.regime_filter import apply_regime_filter
from quant.backtest.strategies.spec import StrategySpec
from quant.backtest.strategies.spec_codec import spec_from_dict, spec_to_dict
from quant.exceptions import ConfigurationError


def test_spec_codec_round_trip():
    original = StrategySpec(
        name="codec-demo",
        style="trend",
        entries=(
            make_entry("macd_zero", weight=0.6, min_history=40),
            make_entry("breakout", weight=0.4, min_history=40),
        ),
        exits=(make_exit("stop_loss"),),
        overlays=(
            make_overlay(
                apply_regime_filter,
                {"vol_ceiling": 0.04},
                name="regime_filter",
            ),
        ),
        cash=500_000.0,
    )
    payload = spec_to_dict(original)
    rebuilt = spec_from_dict(payload)

    assert rebuilt.name == original.name
    assert rebuilt.style == original.style
    assert rebuilt.cash == original.cash
    assert [e.name for e in rebuilt.entries] == [e.name for e in original.entries]
    assert [e.weight for e in rebuilt.entries] == [0.6, 0.4]
    assert [x.name for x in rebuilt.exits] == ["stop_loss"]
    assert [o.name for o in rebuilt.overlays] == ["regime_filter"]


def test_spec_from_dict_rejects_unknown_key():
    with pytest.raises(ConfigurationError, match="未注册"):
        spec_from_dict({
            "name": "bad",
            "style": "trend",
            "entries": [{"key": "not_a_real_strategy", "weight": 1}],
            "exits": [{"key": "stop_loss"}],
        })


def test_spec_from_dict_rejects_non_positive_weight():
    with pytest.raises(ConfigurationError):
        spec_from_dict({
            "name": "bad",
            "style": "trend",
            "entries": [{"key": "dual_ma", "weight": 0}],
            "exits": [{"key": "stop_loss"}],
        })
