"""板块主散资金的统一计算契约。"""

import pytest

from quant.sector.fund_flow import (
    calculate_flow_breakdown,
    cny_to_yi,
    yi_to_cny,
)


def test_explicit_cny_yi_conversion_preserves_sign_and_scale():
    assert cny_to_yi(150_000_000.0) == pytest.approx(1.5)
    assert cny_to_yi(-25_000_000.0) == pytest.approx(-0.25)
    assert yi_to_cny(1.5) == pytest.approx(150_000_000.0)
    assert yi_to_cny(-0.25) == pytest.approx(-25_000_000.0)


def test_explicit_cny_yi_conversion_round_trip_and_rejects_unknown():
    assert yi_to_cny(cny_to_yi(123_456_789.0)) == pytest.approx(123_456_789.0)
    with pytest.raises(ValueError, match="value_cny"):
        cny_to_yi(None)
    with pytest.raises(ValueError, match="value_yi"):
        yi_to_cny(float("inf"))


def test_calculate_flow_breakdown_uses_shared_main_and_retail_definitions():
    result = calculate_flow_breakdown(
        super_inflow=10.0,
        big_inflow=5.0,
        mid_inflow=-3.0,
        small_inflow=-12.0,
    )

    assert result == {
        "main_force_inflow": 15.0,
        "retail_inflow": -15.0,
        "main_retail_diff": 30.0,
    }


def test_calculate_flow_breakdown_rejects_missing_leg_instead_of_using_zero():
    with pytest.raises(ValueError, match="mid_inflow"):
        calculate_flow_breakdown(
            super_inflow=10.0,
            big_inflow=5.0,
            mid_inflow=None,
            small_inflow=-12.0,
        )
