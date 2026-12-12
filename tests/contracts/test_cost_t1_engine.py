"""P2 Task4 Step4：engine_v2 可选 T+1 当日买入不可卖（ETF 豁免）。

口径：next_open 下信号在第 i 根 bar 触发、第 i+1 根 bar 成交。
由于 events.check_partial_order 硬约束要求 fill > submitted(=signal)，同一根
bar 的完整开→平不可能在同一天内合法成交——因此用"跨日信号→买入成交"随后
"同交易日的卖出"来构造 T+1 拦截（卖出在进入偏序校验前即作废，不产生成交）。

- 股票（sh600000）enforce_t1=True：当日买入不可卖，卖出被拦截，仅 1 笔 buy；
- ETF（sh510300）enforce_t1=True：豁免，照常 buy+sell 两笔；
- 股票 enforce_t1=False（默认 CostPolicy）：行为不变，buy+sell 两笔。
"""
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy


def _bars(dates):
    return [
        {"date": d, "open": 10.0, "close": 10.0,
         "high": 10.1, "low": 9.9, "volume": 10000}
        for d in dates
    ]


def _run(code, dates, enforce_t1):
    policy = CostPolicy(fee_rate=0.0, slippage_rate=0.0,
                        enforce_t1=enforce_t1)
    ep = ExecutionPolicy(timing="next_open", max_wait_bars=5)
    _, trades = run_next_open(_bars(dates), [1, -1, 0, 0], policy, ep,
                              cash0=100000, code=code)
    return trades


def test_stock_enforce_t1_blocks_same_day_sell():
    # 买入成交落在 2026-09-16，随后卖出信号同日在 2026-09-16 试图成交 → 被 T+1 拦截
    trades = _run("sh600000", ["2026-09-15", "2026-09-16", "2026-09-16",
                               "2026-09-17"], enforce_t1=True)
    assert len(trades) == 1
    assert trades[0]["side"] == "buy"


def test_etf_exempt_from_t1_when_enforced():
    # ETF 恒豁免：同 enforce_t1 下照常完成买+卖
    trades = _run("sh510300", ["2026-09-15", "2026-09-16", "2026-09-17",
                               "2026-09-18"], enforce_t1=True)
    assert len(trades) == 2
    assert [t["side"] for t in trades] == ["buy", "sell"]


def test_default_no_t1_stock_behavior_unchanged():
    # 默认（enforce_t1=False）：与改造前一致，买+卖各一笔
    trades = _run("sh600000", ["2026-09-15", "2026-09-16", "2026-09-17",
                               "2026-09-18"], enforce_t1=False)
    assert len(trades) == 2
    assert [t["side"] for t in trades] == ["buy", "sell"]
