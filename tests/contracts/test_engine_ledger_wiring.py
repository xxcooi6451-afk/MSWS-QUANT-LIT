"""engine_v2 可选 Ledger 接线契约（A1 第二 PR）。

策略配置可选键：ledger（Ledger 实例）、security_id、cash。
- 未传 ledger：行为与旧版逐字节一致，metrics == {}
- 传入 ledger：成交以未舍入价/费入账，每 bar 收盘 mark_to_market，
  最终 metrics['ledger_equity'] 与 nav 末值一致
- cash 与 ledger 初始现金不一致：抛 ConfigurationError
"""
from __future__ import annotations

import pytest

from quant.common.errors import ConfigurationError
from quant.context import BacktestContext
from quant.engine_v2 import BacktestEngineV2
from quant.ledger import Ledger
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy

BARS = [
    {"date": "2024-01-02", "open": 10.0, "close": 10.0},
    {"date": "2024-01-03", "open": 10.5, "close": 10.5},
    {"date": "2024-01-04", "open": 11.0, "close": 11.0},
]

# 引擎全仓公式不含手续费余量，取现金恰好覆盖含费成本：
# 500 手 × 100 股 × 10.5 × (1 + 0.001) = 500500
CASH = 500_500.0


def _ctx(bars):
    return BacktestContext(
        run_id='r-ledger',
        strategy_id='st1',
        strategy_version='1',
        snapshot_id='s1',
        universe_id='u1',
        universe_version='1',
        calendar_id='CN_A',
        timezone='Asia/Shanghai',
        start_date='2024-01-01',
        end_date='2024-01-06',
        execution_policy=ExecutionPolicy(timing='next_open', max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.001, slippage_rate=0.0),
        random_seed=0,
        simulation_time='2024-01-01T15:00:00',
        data={"bars": bars} if bars else {},
        lineage=RunLineage(run_id='r-ledger', created_at='2024-01-01T00:00:00'),
    )


class TestNoLedgerUnchanged:
    """未接 ledger 时行为与旧版完全一致。"""

    def test_metrics_empty_without_ledger(self):
        eng = BacktestEngineV2()
        res = eng.run(
            context=_ctx(BARS),
            strategy_config={"signals": [1, 0, 0]},
        )
        assert res.metrics == {}


class TestWiring:
    """接入 ledger 后的资金/持仓一致性。"""

    def _run(self):
        eng = BacktestEngineV2()
        led = Ledger(CASH)
        cfg = {
            "cash": CASH,
            "signals": [1, 0, 0],
            "security_id": "SH600000",
            "ledger": led,
        }
        return eng.run(context=_ctx(BARS), strategy_config=cfg), led

    def test_equity_matches_nav(self):
        res, led = self._run()
        assert res.metrics["ledger_equity"] == pytest.approx(res.nav[-1]["value"])

    def test_fill_and_mark_called(self):
        _, led = self._run()
        curve = led.equity_curve()
        # 首笔成交在 bar1 开盘（next_open），此后每 bar 收盘 mark
        assert [e["date"] for e in curve] == ["2024-01-03", "2024-01-04"]

    def test_position_qty_matches_trades(self):
        res, led = self._run()
        buy_qty = sum(t["shares"] for t in res.trades if t["side"] == "buy")
        assert led.snapshot()["positions"]["SH600000"]["qty"] == buy_qty

    def test_no_trade_no_curve_no_fill_recorded(self):
        eng = BacktestEngineV2()
        led = Ledger(CASH)
        cfg = {
            "cash": CASH,
            "signals": [0, 0, 0],
            "security_id": "SH600000",
            "ledger": led,
        }
        res = eng.run(context=_ctx(BARS), strategy_config=cfg)
        assert res.trades == ()
        # 完全无成交时，ledger 对该标的一无所知，不应强行建仓
        assert "SH600000" not in led.snapshot()["positions"]
        assert res.metrics["ledger_equity"] == pytest.approx(CASH)

    def test_cash_mismatch_rejected(self):
        eng = BacktestEngineV2()
        led = Ledger(500_000.0)
        cfg = {
            "cash": CASH,
            "signals": [],
            "security_id": "SH600000",
            "ledger": led,
        }
        with pytest.raises(ConfigurationError):
            eng.run(context=_ctx(BARS), strategy_config=cfg)


class TestRunResultCompat:
    """接线不得改变既有输出结构。"""

    def test_run_result_fields_unchanged(self):
        eng = BacktestEngineV2()
        cfg = {"signals": [1, 0, 0], "cash": CASH}
        r1 = eng.run(context=_ctx(BARS), strategy_config=dict(cfg))
        led = Ledger(CASH)
        cfg2 = dict(cfg, security_id="SH600000", ledger=led)
        r2 = eng.run(context=_ctx(BARS), strategy_config=cfg2)
        assert r1.nav == r2.nav
        assert r1.trades == r2.trades
        assert r1.cancelled == r2.cancelled
