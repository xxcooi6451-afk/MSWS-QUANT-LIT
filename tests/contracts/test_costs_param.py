"""P2 Task4 成本模型库部分：品种表 + 双边费率 fee_for + CostPolicy 字段扩展 + T+1 纯辅助。"""

from quant.costs import available_to_sell, fee_for
from quant.instruments import instrument_type
from quant.policies import CostPolicy


def test_default_costpolicy_behavior_unchanged():
    assert fee_for(10000, "buy", CostPolicy()) == 3.0


def test_asymmetric_fee_rate_sell_priority():
    p = CostPolicy(fee_rate=0.0003, fee_rate_sell=0.001)
    assert fee_for(10000, "sell", p) == 10.0


def test_fee_rate_sell_fallback_to_fee_rate():
    p = CostPolicy(fee_rate=0.0003)
    assert fee_for(10000, "sell", p) == 3.0


def test_min_fee_floor():
    p = CostPolicy(min_fee=5.0)
    assert fee_for(1000, "buy", p) == 5.0


def test_buy_uses_fee_rate_not_sell():
    p = CostPolicy(fee_rate=0.0003, fee_rate_sell=0.001)
    assert fee_for(10000, "buy", p) == 3.0


def test_instrument_type_etf_sh():
    assert instrument_type("sh510300") == "etf"


def test_instrument_type_etf_sz():
    assert instrument_type("sz159915") == "etf"


def test_instrument_type_stock_sh():
    assert instrument_type("sh600000") == "stock"


def test_instrument_type_stock_sz():
    assert instrument_type("sz000001") == "stock"


def test_available_to_sell_ignores_t1_for_stock_when_disabled():
    assert available_to_sell(100, 30, enforce_t1=False, code="sh600000") == 100


def test_available_to_sell_enforces_t1_for_stock():
    assert available_to_sell(100, 30, enforce_t1=True, code="sh600000") == 70


def test_available_to_sell_etf_exempt_when_enforced():
    assert available_to_sell(100, 50, enforce_t1=True, code="sh510300") == 100


def test_available_to_sell_etf_exempt_when_disabled():
    assert available_to_sell(100, 50, enforce_t1=False, code="sh510300") == 100


def _bars(n=4):
    return [
        {"date": "2026-09-0%d" % (i + 1), "open": 10.0, "close": 10.0,
         "high": 10.0, "low": 10.0}
        for i in range(n)
    ]


def _run(cash, policy, code=""):
    from quant.engine_v2 import run_next_open
    from quant.policies import ExecutionPolicy
    return run_next_open(_bars(), [1, -1, 0, 0], policy,
                         ExecutionPolicy(), cash, code=code)


def test_engine_sell_fee_uses_fee_rate_sell_for_stock():
    policy = CostPolicy(fee_rate=0.0003, fee_rate_sell=0.001,
                        slippage_rate=0.0)
    _, trades = _run(200000, policy, code="sh600000")
    buy, sell = trades
    assert buy["fee"] == 60.0      # 200000 * 0.0003
    assert sell["fee"] == 200.0    # 200000 * 0.001（现网无印花税，双边费率口径）


def test_engine_etf_sell_fee_no_stamp_tax():
    policy = CostPolicy(fee_rate=0.0003, fee_rate_sell=0.001,
                        slippage_rate=0.0)
    _, trades = _run(200000, policy, code="sh510300")
    assert trades[1]["fee"] == 200.0  # ETF 卖出仅 fee_rate_sell


def test_engine_min_fee_applies_on_engine_path():
    policy = CostPolicy(fee_rate=0.0003, min_fee=5.0, slippage_rate=0.0)
    _, trades = _run(10000, policy, code="sh600000")
    buy, sell = trades
    assert buy["fee"] == 5.0   # 10000 * 0.0003 = 3 → min_fee
    assert sell["fee"] == 5.0


def test_engine_default_policy_unchanged_golden():
    _, trades = _run(200000, CostPolicy(slippage_rate=0.0))
    buy, sell = trades
    assert buy["fee"] == 60.0   # 改造前 cost * 0.0003
    assert sell["fee"] == 60.0


# ── PortfolioEngine 侧接入（P2 Task4 收尾）─────────────────────────────────

_PORT_DATES = ["2024-01-01", "2024-01-02", "2024-01-03"]


def _port_ctx(cost_policy):
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import ExecutionPolicy
    data = {"bars": {"AAA": [
        {"date": d, "open": 10.0, "close": 10.0} for d in _PORT_DATES]}}
    return BacktestContext(
        run_id="r-c4", strategy_id="st", strategy_version="1",
        snapshot_id="s1", universe_id="u1", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=_PORT_DATES[0], end_date=_PORT_DATES[-1],
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=5),
        cost_policy=cost_policy,
        random_seed=0, simulation_time=_PORT_DATES[0] + "T15:00:00",
        data=data, lineage=RunLineage(
            run_id="r-c4", created_at=_PORT_DATES[0] + "T00:00:00"))


def _port_run(cost_policy, targets, cash=100000.0):
    from quant.portfolio.engine import PortfolioEngine
    return PortfolioEngine().run(
        context=_port_ctx(cost_policy),
        strategy_config={"targets": {"AAA": targets}, "cash": cash})


def test_portfolio_sell_fee_uses_fee_rate_sell():
    p = CostPolicy(fee_rate=0.0003, fee_rate_sell=0.001, slippage_rate=0.0)
    r = _port_run(p, [1000, 0, 0])
    buy, sell = r.trades
    assert buy["fee"] == 3.0    # 10000 * 0.0003
    assert sell["fee"] == 10.0  # 10000 * 0.001（双边费率，无印花税）


def test_portfolio_min_fee_applies():
    p = CostPolicy(fee_rate=0.0003, min_fee=5.0, slippage_rate=0.0)
    r = _port_run(p, [10, 0, 0])  # 10股*10元=100元 → 原始费 0.03 抬到 5.0
    buy, sell = r.trades
    assert buy["fee"] == 5.0
    assert sell["fee"] == 5.0


def test_portfolio_default_policy_unchanged_golden():
    r = _port_run(CostPolicy(slippage_rate=0.0), [1000, 0, 0])
    buy, sell = r.trades
    assert buy["fee"] == 3.0    # 改造前 qty*px*fee_rate
    assert sell["fee"] == 3.0
