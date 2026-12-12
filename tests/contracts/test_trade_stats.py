"""Contracts for comprehensive trade statistics."""

from __future__ import annotations

import pytest

from quant.backtest.trade_stats import TradeStats, compute_trade_stats, pair_round_trips


def _trade(date: str, side: str, price: float, shares: int = 100, fee: float = 5.0):
    return {"date": date, "side": side, "price": price, "shares": shares, "fee": fee}


def _winning_trades(n: int = 5):
    trades = []
    for i in range(n):
        trades.append(_trade(f"2024-01-{i+1:02d}", "buy", 100))
        trades.append(_trade(f"2024-01-{i+10:02d}", "sell", 110))
    return trades


def _losing_trades(n: int = 3):
    trades = []
    for i in range(n):
        trades.append(_trade(f"2024-02-{i+1:02d}", "buy", 100))
        trades.append(_trade(f"2024-02-{i+10:02d}", "sell", 90))
    return trades


def _mixed_trades():
    return _winning_trades(3) + _losing_trades(2)


class TestPairRoundTrips:
    def test_pairs_buy_sell(self):
        trades = [
            _trade("2024-01-15", "buy", 100),
            _trade("2024-01-20", "sell", 110),
        ]
        rts = pair_round_trips(trades)
        assert len(rts) == 1
        assert rts[0]["entry_price"] == 100
        assert rts[0]["exit_price"] == 110
        assert rts[0]["net_pnl"] > 0

    def test_open_buy_no_sell(self):
        trades = [_trade("2024-01-15", "buy", 100)]
        rts = pair_round_trips(trades)
        assert len(rts) == 0

    def test_multiple_round_trips(self):
        trades = _winning_trades(3)
        rts = pair_round_trips(trades)
        assert len(rts) == 3

    def test_pnl_includes_fees(self):
        trades = [
            _trade("2024-01-15", "buy", 100, fee=10),
            _trade("2024-01-20", "sell", 110, fee=10),
        ]
        rts = pair_round_trips(trades)
        # Gross PnL = (110-100)*100 = 1000, fees = 20
        assert rts[0]["gross_pnl"] == 1000
        assert rts[0]["fees"] == 20
        assert rts[0]["net_pnl"] == 980

    def test_holding_days(self):
        trades = [
            _trade("2024-01-15", "buy", 100),
            _trade("2024-01-25", "sell", 105),
        ]
        rts = pair_round_trips(trades)
        assert rts[0]["holding_days"] == 10


class TestComputeTradeStats:
    def test_empty_trades(self):
        result = compute_trade_stats([])
        assert result.total_trades == 0
        assert result.win_rate == 0.0

    def test_all_wins(self):
        result = compute_trade_stats(_winning_trades(5))
        assert result.total_trades == 5
        assert result.win_rate == 1.0
        assert result.max_consecutive_wins == 5
        assert result.max_consecutive_losses == 0
        assert result.profit_factor == 999.0  # No losses

    def test_all_losses(self):
        result = compute_trade_stats(_losing_trades(3))
        assert result.total_trades == 3
        assert result.win_rate == 0.0
        assert result.max_consecutive_losses == 3
        assert result.total_pnl < 0

    def test_mixed(self):
        result = compute_trade_stats(_mixed_trades())
        assert result.total_trades == 5
        assert result.win_rate == pytest.approx(0.6)  # 3 wins out of 5

    def test_profit_factor(self):
        trades = [
            _trade("2024-01-15", "buy", 100, fee=0),
            _trade("2024-01-16", "sell", 120, fee=0),  # Win: +2000
            _trade("2024-01-17", "buy", 100, fee=0),
            _trade("2024-01-18", "sell", 90, fee=0),   # Loss: -1000
        ]
        result = compute_trade_stats(trades)
        assert result.profit_factor == pytest.approx(2.0)  # 2000/1000

    def test_profit_loss_ratio(self):
        trades = [
            _trade("2024-01-15", "buy", 100, fee=0),
            _trade("2024-01-16", "sell", 120, fee=0),  # Win: 2000
            _trade("2024-01-17", "buy", 100, fee=0),
            _trade("2024-01-18", "sell", 90, fee=0),   # Loss: -1000
        ]
        result = compute_trade_stats(trades)
        assert result.profit_loss_ratio == pytest.approx(2.0)

    def test_consecutive_streaks(self):
        trades = [
            _trade("2024-01-01", "buy", 100), _trade("2024-01-02", "sell", 110),  # W
            _trade("2024-01-03", "buy", 100), _trade("2024-01-04", "sell", 105),  # W
            _trade("2024-01-05", "buy", 100), _trade("2024-01-06", "sell", 95),   # L
            _trade("2024-01-07", "buy", 100), _trade("2024-01-08", "sell", 92),    # L
            _trade("2024-01-09", "buy", 100), _trade("2024-01-10", "sell", 93),   # L
            _trade("2024-01-11", "buy", 100), _trade("2024-01-12", "sell", 108),  # W
        ]
        result = compute_trade_stats(trades)
        assert result.max_consecutive_wins == 2
        assert result.max_consecutive_losses == 3

    def test_best_worst_trade(self):
        trades = [
            _trade("2024-01-15", "buy", 100), _trade("2024-01-16", "sell", 120),
            _trade("2024-01-17", "buy", 100), _trade("2024-01-18", "sell", 85),
        ]
        result = compute_trade_stats(trades)
        assert result.best_trade_pnl > 0
        assert result.worst_trade_pnl < 0

    def test_expectancy(self):
        trades = [
            _trade("2024-01-15", "buy", 100, fee=0), _trade("2024-01-16", "sell", 110, fee=0),
            _trade("2024-01-17", "buy", 100, fee=0), _trade("2024-01-18", "sell", 90, fee=0),
        ]
        result = compute_trade_stats(trades)
        # Win: +1000, Loss: -1000, Expectancy: 0
        assert result.expectancy == pytest.approx(0.0)

    def test_avg_holding_days(self):
        trades = [
            _trade("2024-01-15", "buy", 100), _trade("2024-01-17", "sell", 105),  # 2 days
            _trade("2024-01-18", "buy", 100), _trade("2024-01-22", "sell", 105),  # 4 days
        ]
        result = compute_trade_stats(trades)
        assert result.avg_holding_days == pytest.approx(3.0)


class TestTradeStatsDataclass:
    def test_frozen(self):
        stats = TradeStats(
            total_trades=0, win_rate=0, profit_factor=0,
            avg_profit=0, avg_loss=0, profit_loss_ratio=0,
            max_consecutive_wins=0, max_consecutive_losses=0,
            avg_holding_days=0, best_trade_pnl=0, worst_trade_pnl=0,
            expectancy=0, total_pnl=0,
        )
        with pytest.raises(AttributeError):
            stats.total_trades = 100
