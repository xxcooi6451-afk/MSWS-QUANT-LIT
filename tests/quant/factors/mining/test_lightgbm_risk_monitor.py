"""Regression tests for the experimental LightGBM risk monitor."""

from quant.factors.mining.lightgbm.risk_monitor import RiskMonitor


def test_daily_loss_does_not_block_profitable_days():
    monitor = RiskMonitor({"daily_loss_limit": 0.05})

    assert monitor.check_daily_loss(100, 1_000) == []
    assert monitor.blocked is False


def test_daily_loss_blocks_only_losses_beyond_the_limit():
    monitor = RiskMonitor({"daily_loss_limit": 0.05})

    alerts = monitor.check_daily_loss(-51, 1_000)

    assert monitor.blocked is True
    assert alerts[0]["level"] == "CRITICAL"
    assert "日亏损超限" in alerts[0]["message"]


def test_drawdown_uses_the_running_equity_peak():
    monitor = RiskMonitor({"max_drawdown": 0.20})

    assert monitor.check_drawdown(1_000) == []
    assert monitor.check_drawdown(900) == []
    alerts = monitor.check_drawdown(700)

    assert monitor.peak_value == 1_000
    assert monitor.blocked is True
    assert "总回撤" in alerts[0]["message"]


def test_trailing_stop_tracks_the_highest_price_since_entry():
    monitor = RiskMonitor({"trailing_stop": 0.08})
    positions = [{"stock_code": "A", "market_value": 11_000}]

    assert monitor.check_trailing_stop(positions, {"A": 110}, {"A": 100}) == []
    alerts = monitor.check_trailing_stop(positions, {"A": 100}, {"A": 100})

    assert len(alerts) == 1
    assert "移动止损" in alerts[0]["message"]
