"""组合目标生成器 allocators 的测试（此前 0% 覆盖）。

等权/固定权重、费用折算、向下取整到整手，以及全部输入校验分支。
"""
from __future__ import annotations

import pytest

from quant.exceptions import ConfigurationError
from quant.portfolio.allocators import build_targets


def _bars(open_price=10.0, n=2):
    return [{"open": open_price, "date": "2024-01-%02d" % (i + 1)}
            for i in range(n)]


class TestEqualWeight:
    def test_splits_cash_evenly(self):
        targets = build_targets({"A": _bars(10.0), "B": _bars(10.0)},
                                cash=100000.0, lot_size=100)
        # 每个标的分到 50000；10 元/股、100 股/手 → 50 手
        assert targets["A"] == [5000, 5000]
        assert targets["B"] == [5000, 5000]

    def test_target_is_static_across_bars(self):
        targets = build_targets({"A": _bars(10.0, n=5)}, cash=20000.0)
        assert targets["A"] == [2000] * 5

    def test_rounds_down_to_whole_lots(self):
        # 30000 分给 1 个标的；100 元/股、100 股/手 → 3 手
        targets = build_targets({"A": _bars(100.0)}, cash=30000.0, lot_size=100)
        assert targets["A"] == [300, 300]

    def test_insufficient_cash_yields_zero(self):
        targets = build_targets({"A": _bars(1000.0)}, cash=50000.0, lot_size=100)
        assert targets["A"] == [0, 0]


class TestFixedWeight:
    def test_uses_per_symbol_weights(self):
        targets = build_targets(
            {"A": _bars(10.0), "B": _bars(20.0)},
            cash=100000.0, mode="fixed_weight",
            weights={"A": 0.5, "B": 0.5}, lot_size=100)
        assert targets["A"] == [5000, 5000]     # 50000 / 1000 = 50 手
        assert targets["B"] == [2500, 2500]     # 50000 / 2000 = 25 手

    def test_missing_weight_defaults_to_zero(self):
        targets = build_targets(
            {"A": _bars(10.0), "B": _bars(10.0)},
            cash=100000.0, mode="fixed_weight", weights={"A": 0.25})
        assert targets["A"] == [2500, 2500]
        assert targets["B"] == [0, 0]

    def test_weights_below_one_keep_the_remainder_in_cash(self):
        targets = build_targets(
            {"A": _bars(10.0)}, cash=100000.0, mode="fixed_weight",
            weights={"A": 0.1})
        assert targets["A"] == [1000, 1000]

    def test_extra_weight_keys_are_ignored(self):
        targets = build_targets(
            {"A": _bars(10.0)}, cash=10000.0, mode="fixed_weight",
            weights={"A": 1.0, "Z": 5.0})
        assert targets["A"] == [1000, 1000]


class TestFeeHandling:
    def test_fee_reduces_quantity(self):
        no_fee = build_targets({"A": _bars(10.0)}, cash=10000.0, lot_size=100)
        with_fee = build_targets({"A": _bars(10.0)}, cash=10000.0,
                                 lot_size=100, fee_rate=0.01)
        assert no_fee["A"] == [1000, 1000]
        # 10000 / 1.01 = 9900.99 → 9 手
        assert with_fee["A"] == [900, 900]

    def test_zero_fee_is_the_default(self):
        assert build_targets({"A": _bars(10.0)}, cash=1000.0)["A"] == [100, 100]


class TestValidation:
    def test_empty_bars_map(self):
        with pytest.raises(ConfigurationError, match="非空"):
            build_targets({}, cash=1000.0)

    def test_bad_lot_size(self):
        with pytest.raises(ConfigurationError, match="lot_size"):
            build_targets({"A": _bars()}, cash=1000.0, lot_size=0)

    def test_negative_fee_rate(self):
        with pytest.raises(ConfigurationError, match="fee_rate"):
            build_targets({"A": _bars()}, cash=1000.0, fee_rate=-0.1)

    def test_negative_cash(self):
        with pytest.raises(ConfigurationError, match="cash"):
            build_targets({"A": _bars()}, cash=-1.0)

    def test_empty_bar_series(self):
        with pytest.raises(ConfigurationError, match="空 bars"):
            build_targets({"A": []}, cash=1000.0)

    def test_inconsistent_bar_lengths(self):
        with pytest.raises(ConfigurationError, match="长度不一致"):
            build_targets({"A": _bars(n=2), "B": _bars(n=3)}, cash=1000.0)

    def test_non_positive_open_price(self):
        with pytest.raises(ConfigurationError, match="open"):
            build_targets({"A": _bars(0.0)}, cash=1000.0)

    def test_unknown_mode(self):
        with pytest.raises(ConfigurationError, match="未知 mode"):
            build_targets({"A": _bars()}, cash=1000.0, mode="nope")

    def test_fixed_weight_requires_weights(self):
        with pytest.raises(ConfigurationError, match="weights"):
            build_targets({"A": _bars()}, cash=1000.0, mode="fixed_weight")

    def test_negative_weight(self):
        with pytest.raises(ConfigurationError, match="不允许为负"):
            build_targets({"A": _bars()}, cash=1000.0, mode="fixed_weight",
                          weights={"A": -0.5})
