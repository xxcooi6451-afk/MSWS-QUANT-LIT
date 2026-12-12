"""TCA across asset classes: contract multiplier + per-asset fees (plan 6.2)."""
from __future__ import annotations

import pytest

from quant.execution.fee_model import ASSET_FEE_PRESETS
from quant.execution.tca import TCAResult, aggregate_tca, analyze_execution


def _futures_result(**overrides) -> TCAResult:
    base = {
        "symbol": "IF2406",
        "side": "buy",
        "target_quantity": 2.0,
        "filled_quantity": 2.0,
        "fill_rate": 1.0,
        "avg_exec_price": 3010.0,
        "arrival_price": 3000.0,
        "vwap_benchmark": None,
        "twap_benchmark": None,
        "last_market_price": None,
        "participation_rate": None,
        "implementation_shortfall_bps": 10.0,
        "vwap_slippage_bps": None,
        "twap_slippage_bps": None,
        "spread_cost_bps": None,
        "commission": 0.0,
        "market_volume": None,
        "is_complete": True,
        "notional": 3000.0 * 2.0 * 300.0,
        "multiplier": 300.0,
    }
    base.update(overrides)
    return TCAResult(**base)


def test_multiplier_sets_notional_but_leaves_bps_unchanged():
    common = {
        "fills": [{"price": 3010.0, "quantity": 2.0}],
        "side": "buy",
        "target_quantity": 2.0,
        "arrival_price": 3000.0,
        "symbol": "IF2406",
    }
    futures = analyze_execution(**common, multiplier=300.0)
    single = analyze_execution(**common, multiplier=1.0)

    assert futures.notional == pytest.approx(3000.0 * 2.0 * 300.0)
    assert single.notional == pytest.approx(3000.0 * 2.0)
    # bps is scale-free, so the multiplier cancels in the IS ratio
    assert futures.implementation_shortfall_bps == pytest.approx(
        single.implementation_shortfall_bps, rel=1e-12
    )
    assert pytest.approx(33.3333, rel=1e-4) == futures.implementation_shortfall_bps
    assert futures.multiplier == 300.0
    assert any("合约乘数" in note for note in futures.notes)
    assert not any("合约乘数" in note for note in single.notes)


def test_multiplier_must_be_positive():
    with pytest.raises(ValueError):
        analyze_execution(
            [{"price": 10.0, "quantity": 1.0}],
            side="buy",
            target_quantity=1.0,
            arrival_price=10.0,
            multiplier=0.0,
        )


def test_fee_schedule_distinguishes_stock_from_etf_on_sell():
    common = {
        "fills": [{"price": 10.0, "quantity": 1000.0}],
        "side": "sell",
        "target_quantity": 1000.0,
        "arrival_price": 10.0,
        "symbol": "510300",
    }
    stock = analyze_execution(**common, fee_schedule=ASSET_FEE_PRESETS["stock"])
    etf = analyze_execution(**common, fee_schedule=ASSET_FEE_PRESETS["etf"])

    assert stock.commission > etf.commission  # stamp duty only on the stock leg
    # commission feeds IS, so the stock sale costs more in bps
    assert stock.implementation_shortfall_bps > etf.implementation_shortfall_bps


def test_fee_schedule_defaults_to_no_commission():
    no_schedule = analyze_execution(
        [{"price": 10.0, "quantity": 100.0}],
        side="buy",
        target_quantity=100.0,
        arrival_price=10.0,
    )
    assert no_schedule.commission == 0.0


def test_aggregate_weights_by_multiplied_notional():
    futures = _futures_result()  # notional 1.8e6, IS 10bps
    stock = _futures_result(
        symbol="600519",
        target_quantity=1000.0,
        filled_quantity=1000.0,
        avg_exec_price=10.0,
        arrival_price=10.0,
        implementation_shortfall_bps=100.0,
        notional=10.0 * 1000.0,
        multiplier=1.0,
    )  # notional 1e4, IS 100bps
    summary = aggregate_tca([futures, stock])
    expected = (10.0 * 1.8e6 + 100.0 * 1e4) / (1.8e6 + 1e4)
    assert summary["implementation_shortfall_bps"] == pytest.approx(expected, rel=1e-9)
    # the large-notional futures leg dominates, so the mean sits near 10bps
    assert summary["implementation_shortfall_bps"] < 11.0


def test_to_dict_exposes_multi_asset_fields():
    payload = _futures_result().to_dict()
    assert payload["notional"] == pytest.approx(1.8e6)
    assert payload["asset_type"] == "stock"
    assert payload["multiplier"] == 300.0
