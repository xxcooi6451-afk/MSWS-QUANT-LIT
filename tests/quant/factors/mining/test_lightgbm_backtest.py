"""Regression tests for the experimental LightGBM rolling backtest."""
from __future__ import annotations

import pandas as pd
import pytest

from quant.factors.mining.lightgbm.backtest import RollingBacktest, compute_metrics


def _predictions() -> pd.DataFrame:
    return pd.DataFrame([
        {"ts_code": "A", "trade_date": "2026-01-05", "score": 0.9},
        {"ts_code": "B", "trade_date": "2026-01-06", "score": 0.9},
        {"ts_code": "B", "trade_date": "2026-01-07", "score": 0.9},
    ])


def _prices() -> pd.DataFrame:
    rows = []
    daily_prices = {
        "2026-01-05": (("A", 10, 11), ("B", 20, 20)),
        "2026-01-06": (("A", 12, 12), ("B", 20, 22)),
        "2026-01-07": (("A", 12, 12), ("B", 20, 21)),
    }
    for date, codes in daily_prices.items():
        for code, open_price, close_price in codes:
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": date,
                    "open": open_price,
                    "close": close_price,
                }
            )
    return pd.DataFrame(rows)


def test_rolling_backtest_preserves_trade_and_cash_flow_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backtest = RollingBacktest(
        initial_capital=100_000,
        top_k=1,
        max_weight=0.5,
        commission=0,
        stamp_tax=0,
        slippage=0,
    )
    monkeypatch.setattr(backtest, "_summarize", lambda records: list(records))

    records = backtest.run(
        _predictions(),
        _prices(),
        ["2026-01-05", "2026-01-06", "2026-01-07"],
    )

    events = [
        (row["date"], row["action"], row.get("code"))
        for row in records
    ]
    assert events == [
        ("2026-01-05", "SNAPSHOT", None),
        ("2026-01-06", "BUY", "A"),
        ("2026-01-06", "SNAPSHOT", None),
        ("2026-01-07", "SELL", "A"),
        ("2026-01-07", "BUY", "B"),
        ("2026-01-07", "SNAPSHOT", None),
    ]

    _, buy_a, _, sell_a, buy_b, _ = records
    assert (buy_a["price"], buy_a["shares"]) == (12, 4100)
    assert (sell_a["price"], sell_a["shares"], sell_a["pnl"]) == (
        12,
        4100,
        0,
    )
    assert (buy_b["price"], buy_b["shares"]) == (20, 2500)

    snapshots = [row for row in records if row["action"] == "SNAPSHOT"]
    assert [row["capital"] for row in snapshots] == [100_000, 50_800, 50_000]
    assert [row["market_value"] for row in snapshots] == [
        100_000,
        100_000,
        102_500,
    ]
    assert [row["holdings_count"] for row in snapshots] == [0, 1, 1]


def test_signals_execute_at_the_next_trade_day_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backtest = RollingBacktest(
        initial_capital=100_000,
        top_k=1,
        max_weight=0.5,
        commission=0,
        stamp_tax=0,
        slippage=0,
    )
    monkeypatch.setattr(backtest, "_summarize", lambda records: list(records))

    records = backtest.run(
        _predictions(),
        _prices(),
        ["2026-01-05", "2026-01-06", "2026-01-07"],
    )

    first_day = [row for row in records if row["date"] == "2026-01-05"]
    second_day_buy = next(
        row for row in records
        if row["date"] == "2026-01-06" and row["action"] == "BUY"
    )
    assert [row["action"] for row in first_day] == ["SNAPSHOT"]
    assert second_day_buy["code"] == "A"
    assert second_day_buy["price"] == 12


def test_get_price_returns_none_for_missing_columns() -> None:
    backtest = RollingBacktest()

    assert backtest._get_price(pd.DataFrame(), "A", "2026-01-05") is None


def test_get_price_does_not_hide_unexpected_data_errors() -> None:
    class BrokenPrices:
        def __getitem__(self, key):
            raise RuntimeError("price backend failed")

    backtest = RollingBacktest()

    with pytest.raises(RuntimeError, match="price backend failed"):
        backtest._get_price(BrokenPrices(), "A", "2026-01-05")


def test_compute_metrics_uses_the_complete_equity_curve() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
            "market_value": [100.0, 110.0, 99.0],
            "daily_return": [float("nan"), 0.1, -0.1],
        }
    )

    metrics = compute_metrics(frame)

    assert metrics["start_date"] == "2026-01-05"
    assert metrics["end_date"] == "2026-01-07"
    assert metrics["total_return"] == pytest.approx(-0.01)
    assert metrics["annual_return"] == pytest.approx(0.99 ** (365 / 2) - 1)
    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["sharpe_ratio"] == pytest.approx(0, abs=1e-12)
    assert metrics["trading_days"] == 3


def test_compute_metrics_requires_an_equity_curve() -> None:
    assert compute_metrics(pd.DataFrame()) == {}
