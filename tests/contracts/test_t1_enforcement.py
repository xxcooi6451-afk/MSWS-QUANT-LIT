"""P2 Task4 Step4：T+1 引擎接线——分钟粒度下的边界补充契约。

语义与既有 test_cost_t1_engine.py 对齐：same-day sell 在可用量为 0 时
作废（不产生成交），ETF 豁免，默认可关。本文件覆盖分钟 bar（datetime 键）
与同 bar 信号序列（[1, -1, ...] 同日买后立即卖）场景。
"""
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy

_FLAT = CostPolicy(fee_rate=0.0, slippage_rate=0.0)
_FLAT_T1 = CostPolicy(fee_rate=0.0, slippage_rate=0.0, enforce_t1=True)


def _bars():
    return [
        {"date": "2026-09-15", "datetime": "2026-09-15 09:35",
         "open": 10.0, "close": 10.1, "high": 10.2, "low": 9.9,
         "volume": 10000},
        {"date": "2026-09-15", "datetime": "2026-09-15 09:40",
         "open": 10.2, "close": 10.3, "high": 10.4, "low": 10.1,
         "volume": 12000},
        {"date": "2026-09-15", "datetime": "2026-09-15 09:45",
         "open": 10.3, "close": 10.4, "high": 10.5, "low": 10.2,
         "volume": 11000},
        {"date": "2026-09-16", "datetime": "2026-09-16 09:35",
         "open": 10.4, "close": 10.5, "high": 10.6, "low": 10.3,
         "volume": 10000},
    ]


def _run(policy, signals, code):
    exe = ExecutionPolicy(timing="next_open", max_wait_bars=10)
    return run_next_open(_bars(), signals, policy, exe, 100000.0, code=code)


def test_t1_stock_same_day_sell_voided():
    """同日买→卖（分钟内）：stock 在 enforce_t1 下卖单作废，仅 buy 一笔。"""
    nav, trades = _run(_FLAT_T1, [1, -1, 0, 0], "sh600000")
    assert len(trades) == 1
    assert trades[0]["side"] == "buy"
    assert trades[0]["date"] == "2026-09-15"


def test_t1_etf_same_day_sell_allowed():
    """ETF 豁免 T+1：同日买入可同日卖出。"""
    nav, trades = _run(_FLAT_T1, [1, -1, 0, 0], "sh510300")
    assert len(trades) == 2
    assert trades[1]["side"] == "sell" and trades[1]["date"] == "2026-09-15"
    assert trades[1]["fill_time"] == "2026-09-15T09:45"


def test_t1_disabled_same_day_sell_allowed():
    """默认 enforce_t1=False：同日买入同日卖出不受限（既有行为不变）。"""
    nav, trades = _run(_FLAT, [1, -1, 0, 0], "sh600000")
    assert len(trades) == 2
    assert trades[1]["side"] == "sell" and trades[1]["date"] == "2026-09-15"


def test_t1_stock_next_day_sell_unaffected():
    """隔日卖：enforce_t1 下 stock 隔日卖出与默认行为逐点一致。"""
    nav1, trades1 = _run(_FLAT_T1, [1, 0, -1, 0], "sh600000")
    nav2, trades2 = _run(_FLAT, [1, 0, -1, 0], "sh600000")
    assert trades1 == trades2
    assert len(trades1) == 2 and trades1[1]["date"] == "2026-09-16"
    assert nav1 == nav2
