"""Regression contracts for imports required by the committed engine packages."""
from __future__ import annotations

from quant.policies import PriceLimitPolicy, bar_is_tradeable, blocked_by_price_limit
from quant.portfolio.engine import PortfolioEngine
from quant.services import streaming


def test_portfolio_engine_uses_board_aware_price_limits() -> None:
    policy = PriceLimitPolicy(enabled=True)

    assert PortfolioEngine is not None
    assert blocked_by_price_limit(1, 10.0, 11.0, policy, "600000") is True
    assert blocked_by_price_limit(1, 10.0, 11.0, policy, "300750") is False
    assert blocked_by_price_limit(1, 10.0, 12.0, policy, "300750") is True
    assert blocked_by_price_limit(1, 10.0, 12.0, policy, "830799") is False
    assert blocked_by_price_limit(1, 10.0, 13.0, policy, "830799") is True


def test_price_limit_respects_direction_and_disabled_policy() -> None:
    policy = PriceLimitPolicy(enabled=True)

    assert blocked_by_price_limit(-1, 10.0, 9.0, policy, "600000") is True
    assert blocked_by_price_limit(1, 10.0, 9.0, policy, "600000") is False
    assert blocked_by_price_limit(1, 10.0, 11.0, None, "600000") is False
    disabled = PriceLimitPolicy(enabled=False)
    assert blocked_by_price_limit(1, 10.0, 11.0, disabled, "600000") is False


def test_zero_volume_bar_is_suspended_but_missing_volume_is_not_rejected() -> None:
    assert bar_is_tradeable({"volume": 0}) is False
    assert bar_is_tradeable({"available": False, "volume": 100}) is False
    assert bar_is_tradeable({"volume": 100}) is True
    assert bar_is_tradeable({}) is True


def test_streaming_exports_include_available_optional_backends() -> None:
    assert {"StreamingFactorEngine", "StreamAligner", "InMemoryStateBackend"} <= set(
        streaming.__all__
    )
    for backend_name in ("RedisStateBackend", "RocksDBStateBackend"):
        if hasattr(streaming, backend_name):
            assert backend_name in streaming.__all__
