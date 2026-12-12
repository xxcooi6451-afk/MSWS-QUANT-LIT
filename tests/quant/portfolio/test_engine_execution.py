"""组合执行状态机的测试（engine_execution，此前 0% 覆盖）。"""
from __future__ import annotations

from types import SimpleNamespace

from quant.portfolio.engine_config import build_execution_setup
from quant.portfolio.engine_execution import PortfolioExecution


def _context(bars, timing="next_open", run_id="run-1",
             max_wait_bars=1, **cost):
    base = {"fee_rate": 0.0, "slippage_rate": 0.0, "max_order_value_pct": 1.0}
    base.update(cost)
    return SimpleNamespace(
        run_id=run_id,
        data={"bars": bars},
        execution_policy=SimpleNamespace(timing=timing,
                                         max_wait_bars=max_wait_bars),
        cost_policy=SimpleNamespace(**base),
    )


def _bars(opens, closes=None, volume=1000.0):
    closes = closes if closes is not None else opens
    return [
        {"date": "2024-01-%02d" % (i + 2), "open": o, "close": c,
         "volume": volume}
        for i, (o, c) in enumerate(zip(opens, closes, strict=False))
    ]


def _run(bars, targets, timing="next_open", **cfg):
    # cash / max_position_pct 属于 strategy_config；其余（滑点、费用、
    # max_order_value_pct）属于 cost_policy。
    strategy_config = {"targets": targets}
    for key in ("cash", "max_position_pct"):
        if key in cfg:
            strategy_config[key] = cfg.pop(key)
    setup = build_execution_setup(
        _context(bars, timing=timing, **cfg), strategy_config)
    return PortfolioExecution(setup).execute()


class TestNextOpenTiming:
    def test_buy_fills_on_the_following_bar(self):
        execu = _run({"A": _bars([10.0, 10.0, 10.0])}, {"A": [100, 100, 100]})
        assert len(execu.trades) == 1
        trade = execu.trades[0]
        assert trade["side"] == "buy"
        assert trade["qty"] == 100
        assert trade["date"] == "2024-01-03"      # T+1 开盘
        assert execu.shares["A"] == 100
        assert execu.cash == 1_000_000 - 100 * 10.0

    def test_no_trade_when_target_is_zero(self):
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [0, 0]})
        assert execu.trades == []
        assert execu.shares["A"] == 0

    def test_nav_is_recorded_per_bar(self):
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [0, 0]})
        assert [row["date"] for row in execu.nav] == ["2024-01-02", "2024-01-03"]
        assert execu.nav[0]["value"] == 1_000_000.0


class TestSameCloseTiming:
    def test_fills_on_the_signal_bar(self):
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [100, 100]},
                     timing="same_close")
        assert len(execu.trades) == 1
        assert execu.trades[0]["date"] == "2024-01-02"


class TestGuards:
    def test_insufficient_cash_cancels(self):
        # 市值与仓位校验都放行，但滑点让实际成本超过手头现金
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [1000, 1000]},
                     cash=10000.0, max_position_pct=1.0, slippage_rate=0.01)
        assert execu.trades == []
        assert any(c["reason"] == "insufficient_cash" for c in execu.cancelled)

    def test_max_position_pct_cancels(self):
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [50_000, 50_000]},
                     max_position_pct=0.1)
        assert execu.trades == []
        assert any(c["reason"] == "max_position_pct" for c in execu.cancelled)

    def test_untradeable_bar_defers(self):
        bars = _bars([10.0, 10.0, 10.0, 10.0])
        bars[1]["available"] = False
        execu = _run({"A": bars}, {"A": [100, 100, 100, 100]}, max_wait_bars=3)
        # 首日挂单，次日不可成交 → 顺延到第三日
        assert execu.trades[0]["date"] == "2024-01-04"

    def test_zero_volume_is_treated_as_suspended(self):
        bars = _bars([10.0, 10.0, 10.0, 10.0])
        bars[1]["volume"] = 0.0
        execu = _run({"A": bars}, {"A": [100, 100, 100, 100]}, max_wait_bars=3)
        assert execu.trades[0]["date"] == "2024-01-04"

    def test_order_is_cancelled_after_max_wait(self):
        bars = _bars([10.0, 10.0, 10.0, 10.0])
        bars[1]["available"] = False
        execu = _run({"A": bars}, {"A": [100, 100, 100, 100]}, max_wait_bars=1)
        assert execu.trades == []
        assert any(c["reason"] == "max_wait_bars_exceeded"
                   for c in execu.cancelled)


class TestSellPath:
    def test_target_reduction_sells(self):
        execu = _run({"A": _bars([10.0, 10.0, 10.0, 10.0])},
                     {"A": [200, 200, 0, 0]})
        sides = [t["side"] for t in execu.trades]
        assert sides == ["buy", "sell"]
        assert execu.shares["A"] == 0

    def test_sell_does_not_go_below_zero(self):
        execu = _run({"A": _bars([10.0, 10.0])}, {"A": [0, 0]})
        assert execu.shares["A"] == 0
