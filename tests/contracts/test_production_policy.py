"""production profile 的成本策略契约：股票 T+1 不可旁路。"""

from quant.services.backtest_service import resolve_enforce_t1


def test_production_profile_forces_t1():
    assert resolve_enforce_t1({"enforce_t1": False}, "production") is True


def test_development_profile_preserves_t1_default():
    assert resolve_enforce_t1({"enforce_t1": False}, "development") is False
    assert resolve_enforce_t1({}, "development") is False
