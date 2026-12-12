"""停牌撮合契约：`bar.available is False` 时不得理想化成交。

A 股「不可成交」三场景之一（另两个是涨跌停 `test_price_limit_execution.py`
与 T+1 `test_t1_enforcement.py`）。停牌由数据层在 bar 上打 `available=False`
标记，撮合层必须延后而不是按该 bar 的价格成交。
"""
from __future__ import annotations

from quant.backtest.corporate_actions import PriceLimitPolicy
from quant.context import BacktestContext
from quant.engine_v2 import run_next_open
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine


def _bars(*halted: int) -> list[dict]:
    bars = [
        {"date": "2026-09-01", "open": 10.0, "high": 10.2,
         "low": 9.8, "close": 10.0, "volume": 100000},
        {"date": "2026-09-02", "open": 11.0, "high": 11.2,
         "low": 10.8, "close": 11.0, "volume": 100000},
        {"date": "2026-09-03", "open": 12.0, "high": 12.2,
         "low": 11.8, "close": 12.0, "volume": 100000},
    ]
    for index in halted:
        bars[index]["available"] = False
    return bars


def _context(bars, *, timing: str = "next_open", max_wait_bars: int = 2):
    return BacktestContext(
        run_id="suspension",
        strategy_id="test",
        strategy_version="1",
        snapshot_id="test",
        universe_id="test",
        universe_version="1",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date=bars[0]["date"],
        end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(
            timing=timing, max_wait_bars=max_wait_bars),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=1,
        simulation_time="2026-09-01T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(
            run_id="suspension", created_at="2026-09-01T15:00:00"),
        price_limit_policy=PriceLimitPolicy(enabled=False),
    )


def _run_portfolio(bars, *, timing: str = "next_open", max_wait_bars: int = 2):
    return PortfolioEngine().run(
        context=_context(
            bars, timing=timing,
            max_wait_bars=max_wait_bars,
        ),
        strategy_config={
            "targets": {"AAA": [100, 100, 100]},
            "cash": 100000.0,
        },
    )


def test_engine_v2_defers_buy_on_halted_day():
    """停牌日不成交，顺延到下一个可交易 bar（价格用顺延日）。"""
    _, trades = run_next_open(
        _bars(1), [1, 0, 0],
        CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        ExecutionPolicy(timing="next_open", max_wait_bars=2),
        100000.0,
        price_limit_policy=PriceLimitPolicy(enabled=False),
    )

    assert len(trades) == 1
    assert trades[0]["date"] == "2026-09-03"


def test_portfolio_engine_defers_buy_on_halted_day():
    result = _run_portfolio(_bars(1))

    assert len(result.trades) == 1
    assert result.trades[0]["date"] == "2026-09-03"
    assert result.trades[0]["price"] == 12.0  # 顺延日的价格，而非停牌日 11.0


def test_halted_day_never_fills_same_bar():
    """same_close（当日收盘成交）也不能在停牌 bar 上成交，必须顺延。"""
    result = _run_portfolio(_bars(0), timing="same_close")

    assert len(result.trades) == 1
    assert result.trades[0]["date"] == "2026-09-02"


def test_halted_beyond_max_wait_is_cancelled():
    """一直停牌 → 不成交，且按 max_wait_bars 记录撤单原因。"""
    result = _run_portfolio(_bars(0, 1, 2), max_wait_bars=1)

    assert result.trades == ()
    assert result.cancelled
    assert result.cancelled[0]["reason"] == "max_wait_bars_exceeded"


def test_zero_volume_bar_is_treated_as_suspended():
    """真实数据里停牌日往往只有一根零成交 bar（没有 available 标记）。"""
    bars = _bars()
    bars[1]["volume"] = 0

    result = _run_portfolio(bars)

    assert len(result.trades) == 1
    assert result.trades[0]["date"] == "2026-09-03"
    assert result.trades[0]["price"] == 12.0


def test_bar_is_tradeable_rules():
    from quant.policies import bar_is_tradeable

    # explicit flag wins
    assert bar_is_tradeable({"available": False, "volume": 1000}) is False
    assert bar_is_tradeable({"available": True, "volume": 0}) is False
    # zero volume means halted (no explicit flag)
    assert bar_is_tradeable({"volume": 0}) is False
    assert bar_is_tradeable({"volume": 0.0}) is False
    # unknown / malformed volume must not invent a halt
    assert bar_is_tradeable({"open": 10.0}) is True
    assert bar_is_tradeable({"volume": None}) is True
    assert bar_is_tradeable({"volume": "n/a"}) is True
