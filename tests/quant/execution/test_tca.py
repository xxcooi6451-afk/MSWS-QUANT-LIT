"""Transaction Cost Analysis contracts (plan 6.2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from quant.execution.tca import (
    TCAResult,
    aggregate_tca,
    analyze_algorithm_result,
    analyze_execution,
    benchmark_prices,
    write_tca_report,
)


@pytest.fixture()
def tca_dir():
    root = Path(__file__).resolve().parent / "_tca_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


BARS = [
    {"close": 10.0, "volume": 1000},
    {"close": 11.0, "volume": 500},
    {"close": 12.0, "volume": 500},
]


def _fills(price: float, quantity: float = 100.0):
    return [{"price": price, "quantity": quantity}]


# -- benchmarks --------------------------------------------------------------


def test_benchmark_prices_vwap_twap_and_volume():
    vwap, twap, last, volume = benchmark_prices(
        [{"close": 10.0, "volume": 1}, {"close": 12.0, "volume": 3}]
    )
    assert vwap == pytest.approx(11.5)
    assert twap == pytest.approx(11.0)
    assert last == pytest.approx(12.0)
    assert volume == pytest.approx(4.0)


def test_benchmark_without_volume_degrades_to_twap():
    vwap, twap, last, volume = benchmark_prices([{"close": 10.0}, {"close": 14.0}])
    assert vwap == pytest.approx(twap) == pytest.approx(12.0)
    assert volume is None


def test_benchmark_requires_close_column():
    with pytest.raises(ValueError):
        benchmark_prices([{"volume": 1}])


# -- IS / slippage -----------------------------------------------------------


def test_at_benchmark_execution_has_zero_shortfall():
    result = analyze_execution(
        _fills(10.0), side="buy", target_quantity=100.0,
        arrival_price=10.0, market_bars=[{"close": 10.0, "volume": 100}],
    )
    assert result.implementation_shortfall_bps == pytest.approx(0.0, abs=1e-9)
    assert result.vwap_slippage_bps == pytest.approx(0.0, abs=1e-9)
    assert result.twap_slippage_bps == pytest.approx(0.0, abs=1e-9)
    assert result.is_complete is True


def test_adverse_execution_is_positive_for_both_sides():
    buy = analyze_execution(
        _fills(10.5), side="buy", target_quantity=100.0, arrival_price=10.0
    )
    sell = analyze_execution(
        _fills(9.5), side="sell", target_quantity=100.0, arrival_price=10.0
    )
    assert buy.implementation_shortfall_bps == pytest.approx(500.0)
    assert sell.implementation_shortfall_bps == pytest.approx(500.0)


def test_vwap_and_twap_slippage_use_execution_average():
    result = analyze_execution(
        _fills(11.0), side="buy", target_quantity=100.0,
        arrival_price=10.0, market_bars=BARS,
    )
    # VWAP = (10*1000 + 11*500 + 12*500) / 2000 = 10.75
    assert result.vwap_benchmark == pytest.approx(10.75)
    assert result.vwap_slippage_bps == pytest.approx(
        (11.0 - 10.75) / 10.75 * 10_000, rel=1e-6
    )
    assert result.twap_benchmark == pytest.approx(11.0)
    assert result.twap_slippage_bps == pytest.approx(0.0, abs=1e-9)


def test_partial_fill_adds_opportunity_cost_and_participation():
    result = analyze_execution(
        _fills(10.2, 100.0),
        side="buy",
        target_quantity=200.0,
        arrival_price=10.0,
        market_bars=BARS,
        symbol="600519",
    )
    assert result.fill_rate == pytest.approx(0.5)
    assert result.is_complete is False
    # executed impact + opportunity cost vs the window's last price
    assert result.last_market_price == pytest.approx(12.0)
    expected = ((0.2 * 100) + ((12.0 - 10.0) * 100)) / (10 * 200) * 10_000
    assert result.implementation_shortfall_bps == pytest.approx(expected, rel=1e-6)
    assert result.participation_rate == pytest.approx(100 / 2000)
    assert any("未成交" in note for note in result.notes)


def test_commission_is_included_in_shortfall():
    without = analyze_execution(
        _fills(10.0), side="buy", target_quantity=100.0, arrival_price=10.0
    )
    with_fee = analyze_execution(
        _fills(10.0), side="buy", target_quantity=100.0,
        arrival_price=10.0, commission=200.0,
    )
    assert with_fee.implementation_shortfall_bps - without.implementation_shortfall_bps == pytest.approx(2000.0)


def test_missing_market_data_is_reported():
    result = analyze_execution(_fills(10.0), side="buy", target_quantity=100.0)
    assert result.vwap_benchmark is None and result.twap_benchmark is None
    assert result.participation_rate is None
    assert result.arrival_price == pytest.approx(10.0)  # falls back to exec price
    assert result.implementation_shortfall_bps == pytest.approx(0.0, abs=1e-9)
    assert any("arrival_price" in note for note in result.notes)
    assert any("成交量" in note for note in result.notes)


# -- aggregate / export ------------------------------------------------------


def test_aggregate_tca_weights_by_notional():
    small = analyze_execution(
        _fills(10.1, 100.0), side="buy", target_quantity=100.0, arrival_price=10.0
    )
    large = analyze_execution(
        _fills(10.0, 10_000.0), side="buy", target_quantity=10_000.0, arrival_price=10.0
    )
    summary = aggregate_tca([small, large])
    assert summary["count"] == 2
    assert summary["implementation_shortfall_bps"] < small.implementation_shortfall_bps
    assert summary["fill_rate"] == pytest.approx(1.0)
    assert summary["incomplete"] == []


def test_report_export_writes_json_and_markdown(tca_dir):
    result = analyze_execution(
        _fills(10.5), side="buy", target_quantity=200.0,
        arrival_price=10.0, market_bars=BARS, symbol="600519",
    )
    written = write_tca_report(result, tca_dir / "tca.json")
    assert len(written) == 2

    payload = json.loads((tca_dir / "tca.json").read_text(encoding="utf-8"))
    assert payload["symbol"] == "600519"
    assert payload["implementation_shortfall_bps"] == pytest.approx(
        result.implementation_shortfall_bps
    )
    assert payload["generated_at"]

    markdown = (tca_dir / "tca.md").read_text(encoding="utf-8")
    assert "交易成本分析（TCA）" in markdown
    assert "实现落差 IS" in markdown


def test_result_dataclass_round_trip():
    result = analyze_execution(
        _fills(10.0), side="sell", target_quantity=100.0, arrival_price=10.0
    )
    assert isinstance(result, TCAResult)
    payload = result.to_dict()
    assert payload["side"] == "sell"
    assert set(payload) >= {
        "implementation_shortfall_bps",
        "vwap_slippage_bps",
        "twap_slippage_bps",
        "participation_rate",
    }


# -- guards ------------------------------------------------------------------


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        analyze_execution(_fills(10.0), side="buy", target_quantity=0)
    with pytest.raises(ValueError):
        analyze_execution([], side="buy", target_quantity=100)
    with pytest.raises(ValueError):
        analyze_execution([{"price": 1.0}], side="buy", target_quantity=100)
    with pytest.raises(ValueError):
        analyze_execution(_fills(10.0), side="sideways", target_quantity=100)
    with pytest.raises(ValueError):
        analyze_execution(_fills(10.0), side="buy", target_quantity=100, arrival_price=0)


# -- execution-algorithm adapter --------------------------------------------


def test_algorithm_result_adapter_builds_tca():
    from types import SimpleNamespace

    result = SimpleNamespace(
        filled_quantity=100.0,
        avg_price=10.5,
        target_quantity=100.0,
        side="buy",
        symbol="600519",
    )
    tca = analyze_algorithm_result(result, arrival_price=10.0)
    assert tca.symbol == "600519"
    assert tca.implementation_shortfall_bps == pytest.approx(500.0)
    assert tca.is_complete is True
    assert any("聚合" in note for note in tca.notes)


def test_algorithm_result_adapter_rejects_empty_result():
    from types import SimpleNamespace

    empty = SimpleNamespace(
        filled_quantity=0.0, avg_price=None, target_quantity=100.0,
        side="buy", symbol="X",
    )
    with pytest.raises(ValueError):
        analyze_algorithm_result(empty, arrival_price=10.0)


# -- spread cost (plan 6.2 多资产遗留项) --------------------------------------


def _spread_tca(**kwargs):
    return analyze_execution(
        _fills(10.0, 100.0),
        side=kwargs.pop("side", "buy"),
        target_quantity=100.0,
        arrival_price=10.0,
        **kwargs,
    )


def test_spread_cost_from_explicit_quote_is_half_spread_bps():
    tca = _spread_tca(bid=9.99, ask=10.01)
    # mid 10.00, half-spread 0.01 -> 10 bps
    assert tca.spread_cost_bps == pytest.approx(10.0, rel=1e-9)


def test_spread_cost_from_bar_bid_ask_columns():
    bars = [
        {"close": 10.0, "volume": 100, "bid": 9.98, "ask": 10.02},
        {"close": 10.0, "volume": 100, "bid": 9.99, "ask": 10.01},
    ]
    tca = _spread_tca(market_bars=bars)
    assert tca.spread_cost_bps == pytest.approx(10.0, rel=1e-9)  # last row


def test_spread_cost_is_sign_free():
    buy = _spread_tca(side="buy", bid=9.99, ask=10.01)
    sell = _spread_tca(side="sell", bid=9.99, ask=10.01)
    assert buy.spread_cost_bps == pytest.approx(sell.spread_cost_bps, rel=1e-12)


def test_spread_cost_absent_or_invalid_is_none():
    assert _spread_tca().spread_cost_bps is None
    assert _spread_tca(bid=10.01, ask=9.99).spread_cost_bps is None  # crossed
    assert _spread_tca(bid=0.0, ask=10.0).spread_cost_bps is None
    # bars without bid/ask columns cannot supply a quote
    assert _spread_tca(market_bars=BARS).spread_cost_bps is None


def test_spread_cost_is_serialised():
    payload = _spread_tca(bid=9.99, ask=10.01).to_dict()
    assert payload["spread_cost_bps"] == pytest.approx(10.0, rel=1e-9)


def test_algorithm_result_adapter_passes_quote_through():
    from types import SimpleNamespace

    result = SimpleNamespace(
        filled_quantity=100.0, avg_price=10.0, target_quantity=100.0,
        side="buy", symbol="600519",
    )
    tca = analyze_algorithm_result(result, arrival_price=10.0, bid=9.99, ask=10.01)
    assert tca.spread_cost_bps == pytest.approx(10.0, rel=1e-9)
