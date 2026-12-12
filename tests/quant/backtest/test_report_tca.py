"""Backtest report TCA section (plan 6.2 closure)."""
from __future__ import annotations

from quant.backtest.report_backtest import generate_backtest_markdown


def _run(trades, bars=None) -> dict:
    return {
        "symbol": "600519",
        "start": "2026-01-05",
        "end": "2026-01-06",
        "metrics": {"total_return": 1.5, "max_drawdown": -2.0, "sharpe": 1.1},
        "nav": [
            {"date": "2026-01-05", "value": 1_000_000},
            {"date": "2026-01-06", "value": 1_015_000},
        ],
        "trades": list(trades),
        "bars": bars or {},
    }


TRADES = [
    {"date": "2026-01-05", "side": "buy", "price": 10.0, "shares": 100, "fee": 5.0},
    {"date": "2026-01-06", "side": "buy", "price": 10.5, "shares": 100, "fee": 5.0},
]

BARS = {
    "600519": [
        {"close": 10.0, "volume": 1000},
        {"close": 11.0, "volume": 500},
    ]
}


def test_report_contains_tca_section_with_metrics():
    markdown = generate_backtest_markdown(_run(TRADES, BARS))
    assert "## TCA（交易成本分析）" in markdown
    assert "| 标的 | 方向 | 成交量 | 成交均价 | IS(bps) |" in markdown

    # avg exec = 10.25, arrival = 10.0, commission = 10 → 250 + 50 = 300 bps
    assert "300.00" in markdown
    # VWAP = 10.3333 → (10.25 - 10.3333) / 10.3333 * 10000 ≈ -80.65 bps
    assert "-80.6" in markdown
    # TWAP = 10.5 → -238.10 bps
    assert "-238.1" in markdown

    assert "名义加权 IS" in markdown
    assert "机会成本不可得" in markdown
    assert "600519" in markdown and "| buy |" in markdown


def test_report_without_trades_has_no_tca_section():
    markdown = generate_backtest_markdown(_run([]))
    assert "## TCA（交易成本分析）" not in markdown
    assert "## 交易" in markdown


def test_report_without_market_bars_degrades_gracefully():
    markdown = generate_backtest_markdown(_run(TRADES))
    assert "## TCA（交易成本分析）" in markdown
    # VWAP/TWAP columns fall back to em-dashes when no bars are provided
    assert "—" in markdown
    # arrival falls back to the first fill price (10.0) → 250 + 50 = 300 bps
    assert "300.00" in markdown
    assert "首笔成交价作为到达价代理" in markdown


def test_trades_without_price_or_shares_are_skipped():
    markdown = generate_backtest_markdown(
        _run([{"date": "2026-01-05", "side": "buy", "fee": 1.0}])
    )
    assert "## TCA（交易成本分析）" not in markdown
    # the raw trade table still renders
    assert "## 交易" in markdown


def test_symbol_falls_back_to_run_symbol_when_trade_lacks_code():
    markdown = generate_backtest_markdown(_run(TRADES, BARS))
    assert "600519" in markdown
