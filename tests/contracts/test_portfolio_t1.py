"""组合引擎 T+1 接线契约：CostPolicy.enforce_t1 在 PortfolioEngine 生效。

语义（与单标的 engine_v2 的"作废"不同，目标差值驱动模型下采用顺延）：
- 按标的维护当日买入量，卖单可用量 = 持仓 − 当日买入量（costs.available_to_sell）；
- 可用量不足以覆盖卖出量时，当日卖单顺延（订单保留），跨日重置后成交；
- ETF（instrument_type=='etf'）豁免；默认 enforce_t1=False 行为不变。
"""
from quant.context import BacktestContext
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine

_FLAT = CostPolicy(fee_rate=0.0, slippage_rate=0.0)
_FLAT_T1 = CostPolicy(fee_rate=0.0, slippage_rate=0.0, enforce_t1=True)


def _bar(d, px=10.0):
    return {"date": d, "open": px, "high": px, "low": px, "close": px,
            "volume": 100000}


def _run(code, targets_list, policy, dates):
    bars = [_bar(d) for d in dates]
    ctx = BacktestContext(
        run_id="t1", strategy_id="st1", strategy_version="1",
        snapshot_id="s1", universe_id="u1", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=dates[0], end_date=dates[-1],
        cost_policy=policy,
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=10),
        random_seed=0, simulation_time="2026-09-15T09:30:00",
        data={"bars": {code: bars}},
        lineage=RunLineage(run_id="t1", created_at="2026-09-15T00:00:00"))
    cfg = {"targets": {code: targets_list}, "cash": 1_000_000}
    return PortfolioEngine().run(context=ctx, strategy_config=cfg)


# 同日翻转场景：前三个 bar 同日（09-15），第四个跨日（09-16）。
# next_open：i=0 挂买单 → i=1(09-15) 成交；i=1 目标翻 0 → 卖单挂出
# → i=2(09-15 同日) 尝试；T+1 下顺延到 i=3(09-16)。
_SAME_DAY = ["2026-09-15", "2026-09-15", "2026-09-15", "2026-09-16"]
_FLIP = [100, 0, 0, 0]


def test_portfolio_t1_stock_same_day_sell_deferred():
    """同日买→卖：stock 卖单顺延至次日成交。"""
    r = _run("sh600000", _FLIP, _FLAT_T1, _SAME_DAY)
    buys = [t for t in r.trades if t["side"] == "buy"]
    sells = [t for t in r.trades if t["side"] == "sell"]
    assert len(buys) == 1 and buys[0]["date"] == "2026-09-15"
    assert len(sells) == 1 and sells[0]["date"] == "2026-09-16"
    assert not r.cancelled


def test_portfolio_t1_etf_same_day_sell_allowed():
    """ETF 豁免：同日买同日可卖。"""
    r = _run("sh510300", _FLIP, _FLAT_T1, _SAME_DAY)
    sells = [t for t in r.trades if t["side"] == "sell"]
    assert len(sells) == 1 and sells[0]["date"] == "2026-09-15"


def test_portfolio_t1_disabled_same_day_sell_allowed():
    """默认 enforce_t1=False：同日翻转照常卖出（既有行为不变）。"""
    r = _run("sh600000", _FLIP, _FLAT, _SAME_DAY)
    sells = [t for t in r.trades if t["side"] == "sell"]
    assert len(sells) == 1 and sells[0]["date"] == "2026-09-15"


def test_portfolio_t1_daily_reduce_unaffected():
    """跨日减仓：enforce_t1 下与默认行为逐点一致（当日买入量不阻碍隔日卖）。"""
    days = ["2026-09-15", "2026-09-16", "2026-09-17"]
    r1 = _run("sh600000", [100, 50, 50], _FLAT_T1, days)
    r2 = _run("sh600000", [100, 50, 50], _FLAT, days)
    assert r1.trades == r2.trades
    assert r1.nav == r2.nav
