import pytest

from quant.exceptions import ConfigurationError
from quant.portfolio.allocators import build_targets


def _bars(closes):
    return [{"date": f"2026-09-{10+i:02d}", "open": c, "close": c,
             "high": c, "low": c, "volume": 1000}
            for i, c in enumerate(closes)]


def test_equal_weight_two_sids():
    bm = {"a": _bars([10.0, 11.0]), "b": _bars([20.0, 22.0])}
    t = build_targets(bm, cash=1_000_000)
    assert t["a"] == [50000, 50000]
    assert t["b"] == [25000, 25000]


def test_lot_rounding():
    bm = {"a": _bars([3.3])}
    t = build_targets(bm, cash=10_000)
    assert t["a"] == [3000]


def test_fixed_weight_partial_cash():
    bm = {"a": _bars([10.0]), "b": _bars([10.0])}
    t = build_targets(bm, cash=1_000_000, mode="fixed_weight",
                      weights={"a": 0.6, "b": 0.2})
    assert t["a"] == [60000]
    assert t["b"] == [20000]


def test_fixed_weight_requires_weights():
    with pytest.raises(ConfigurationError):
        build_targets({"a": _bars([1.0])}, 1000, mode="fixed_weight")


def test_misaligned_bars_raise():
    with pytest.raises(ConfigurationError):
        build_targets({"a": _bars([1.0]), "b": _bars([1.0, 2.0])}, 1000)


def test_fee_rate_reserves_fee_room():
    bm = {"a": _bars([10.0]), "b": _bars([20.0])}
    no_fee = build_targets(bm, cash=1_000_000)
    with_fee = build_targets(bm, cash=1_000_000, fee_rate=0.001)
    assert with_fee["a"][0] < no_fee["a"][0]
    assert with_fee["b"][0] < no_fee["b"][0]
    assert with_fee["a"][0] % 100 == 0
    assert with_fee["b"][0] % 100 == 0


def test_fee_rate_zero_byte_identical():
    bm = {"a": _bars([3.3]), "b": _bars([7.7])}
    assert build_targets(bm, 12_345, fee_rate=0.0) == \
           build_targets(bm, 12_345)


def test_fixed_weight_fee_rate():
    bm = {"a": _bars([10.0]), "b": _bars([10.0])}
    t = build_targets(bm, cash=1_000_000, mode="fixed_weight",
                      weights={"a": 0.6, "b": 0.2}, fee_rate=0.001)
    assert t["a"][0] < 60000 and t["a"][0] % 100 == 0
    assert t["b"][0] < 20000 and t["b"][0] % 100 == 0


def test_open_zero_raises():
    with pytest.raises(ConfigurationError, match="a"):
        build_targets({"a": _bars([0.0])}, 1000, fee_rate=0.001)


def test_open_negative_raises():
    with pytest.raises(ConfigurationError, match="a"):
        build_targets({"a": _bars([-1.0])}, 1000)
