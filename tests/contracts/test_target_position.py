"""P0-C: TargetPosition 数据类与权重换算契约。"""
from dataclasses import FrozenInstanceError

import pytest

from quant.portfolio.target_position import TargetPosition, build_targets


def test_target_position_frozen_and_validates():
    tp = TargetPosition(security_id="sh600519", qty=100)
    assert tp.security_id == "sh600519" and tp.qty == 100
    with pytest.raises(ValueError):
        TargetPosition(security_id="sh600519", qty=-1)
    with pytest.raises(FrozenInstanceError):
        tp.qty = 200


def test_build_targets_weight_to_board_lots():
    tg = build_targets(
        weights={"a": 0.5, "b": 0.5},
        prices={"a": 100.0, "b": 200.0},
        cash=1_000_000.0)
    assert tg["a"] == 5000
    assert tg["b"] == 2500


def test_build_targets_rounds_down_to_board_lot():
    tg = build_targets(weights={"a": 1.0}, prices={"a": 333.0},
                       cash=100_000.0)
    assert tg["a"] == 300


def test_build_targets_rejects_bad_weights():
    with pytest.raises(ValueError):
        build_targets({"a": 0.7, "b": 0.5}, {"a": 1.0, "b": 1.0}, 1e5)
    with pytest.raises(ValueError):
        build_targets({"a": -0.1, "b": 1.0}, {"a": 1.0, "b": 1.0}, 1e5)
    with pytest.raises(ValueError):
        build_targets({"a": 1.0}, {"a": 0.0}, 1e5)
    with pytest.raises(ValueError):
        build_targets({"a": 1.0}, {"a": 1.0, "b": 2.0}, 1e5)


def test_build_targets_respects_lot_size_param():
    tg = build_targets({"a": 1.0}, {"a": 333.0}, 100_000.0, lot_size=1)
    assert tg["a"] == 300
    tg2 = build_targets({"a": 1.0}, {"a": 337.0}, 100_000.0, lot_size=1)
    assert tg2["a"] == 296
