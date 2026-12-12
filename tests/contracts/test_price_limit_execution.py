"""涨跌停撮合契约：买单遇涨停、卖单遇跌停不得理想化成交。"""

from quant.backtest.corporate_actions import PriceLimitPolicy
from quant.context import BacktestContext
from quant.engine_v2 import run_next_open
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine


def _bars():
    return [
        {"date": "2026-09-01", "open": 10.0, "high": 10.2,
         "low": 9.8, "close": 10.0, "volume": 100000},
        {"date": "2026-09-02", "open": 11.0, "high": 11.0,
         "low": 11.0, "close": 11.0, "volume": 100},
        {"date": "2026-09-03", "open": 11.0, "high": 11.2,
         "low": 10.8, "close": 11.0, "volume": 100000},
    ]


def test_engine_v2_defers_buy_on_limit_up_open():
    policy = PriceLimitPolicy(enabled=True)
    _, trades = run_next_open(
        _bars(), [1, 0, 0],
        CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        ExecutionPolicy(timing="next_open", max_wait_bars=2),
        100000.0,
        price_limit_policy=policy,
    )

    assert len(trades) == 1
    assert trades[0]["date"] == "2026-09-03"


def test_portfolio_defers_buy_on_limit_up_open():
    bars = _bars()
    context = BacktestContext(
        run_id="price-limit",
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
            timing="next_open", max_wait_bars=2),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=1,
        simulation_time="2026-09-01T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(
            run_id="price-limit", created_at="2026-09-01T15:00:00"),
        price_limit_policy=PriceLimitPolicy(enabled=True),
    )
    result = PortfolioEngine().run(
        context=context,
        strategy_config={
            "targets": {"AAA": [100, 100, 100]},
            "cash": 100000.0,
        },
    )

    assert len(result.trades) == 1
    assert result.trades[0]["date"] == "2026-09-03"
