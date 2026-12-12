"""A4 契约测试：PortfolioEngine 事前强制风控插件链。

口径见 docs/superpowers/specs/2026-09-14-a4-risk-chain-design.md：
- 仅拦截买单（I-R1 卖出永远放行）；
- 无 risk_chain 时与 A3 逐字节一致（I-R2）；
- block 只记 rejected，不进 trades/cancelled（I-R3）；
- 风控不产生合成订单（I-R4）。
"""

import pytest

from quant.context import BacktestContext
from quant.exceptions import ConfigurationError
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine
from quant.portfolio.risk import (
    CircuitBreaker,
    DrawdownGate,
    PositionCap,
    build_risk_plugins,
)

# 忽略 ConfigurationError 重复导入告警（RUN 时校验用）


def _ctx(data, timing="next_open"):
    return BacktestContext(
        run_id="r-a4",
        strategy_id="st1",
        strategy_version="1",
        snapshot_id="s1",
        universe_id="u1",
        universe_version="1",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date="2024-01-01",
        end_date="2024-01-10",
        execution_policy=ExecutionPolicy(timing=timing, max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=0,
        simulation_time="2024-01-01T15:00:00",
        data=data,
        lineage=RunLineage(run_id="r-a4", created_at="2024-01-01T00:00:00"),
    )


def _bars(dates, price=10.0, available=True):
    return [
        {"date": d, "open": price, "close": price, "available": available}
        for d in dates
    ]


DATES3 = ["2024-01-01", "2024-01-02", "2024-01-03"]
DATES4 = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]


def _run(bars_map, targets, cash=100000.0, timing="next_open", risk=None):
    cfg = {"targets": targets, "cash": cash}
    if risk is not None:
        cfg["risk_chain"] = risk
    return PortfolioEngine().run(
        context=_ctx({"bars": bars_map}, timing), strategy_config=cfg
    )


class TestChain:
    """链抽象：放行 / 短路阻断。"""

    def test_allow_passes_through_and_zero_rejected(self):
        r = _run(
            {"AAA": _bars(DATES3)},
            {"AAA": [1000, 1000, 1000]},
            risk=PositionCap(max_qty=5000),
        )
        assert len(r.trades) == 1
        assert r.metrics.get("rejected", []) == []

    def test_block_shortcircuits_and_quiet(self):
        r = _run(
            {"AAA": _bars(DATES3)},
            {"AAA": [5000, 5000, 5000]},
            risk=PositionCap(max_qty=1000),
        )
        # 目标 5000 > cap 1000 → 阻断
        assert len(r.trades) == 0
        assert len(r.metrics["rejected"]) == 1
        ev = r.metrics["rejected"][0]
        assert ev["reason"] == "position_cap"
        assert ev["security_id"] == "AAA"
        assert ev["plugin"] == "position_cap"


class TestPositionCap:
    """限额：持仓超过 max_qty 即阻断买入。"""

    def test_buy_over_cap_blocked(self):
        r = _run(
            {"AAA": _bars(DATES3), "BBB": _bars(DATES3)},
            {"AAA": [0, 1500, 1500], "BBB": [0, 0, 0]},
            risk=PositionCap(max_qty=1000),
        )
        assert len(r.trades) == 0
        assert r.metrics["rejected"][0]["reason"] == "position_cap"

    def test_reduce_then_buy_back_within_cap(self):
        # 买 1000（允许→bar1）→ 卖 1000（bar2）→ 再买 1000（bar3），均在 cap 内
        targets = [1000, 0, 1000, 1000]
        r = _run(
            {"AAA": _bars(DATES4)}, {"AAA": targets}, risk=PositionCap(max_qty=1000)
        )
        assert [t["side"] for t in r.trades] == ["buy", "sell", "buy"]
        assert len(r.metrics["rejected"]) == 0


class TestDrawdownGate:
    """止损：深亏标的阻断加仓。"""

    def test_deeply_los_stock_add_blocked(self):
        # bar0 下买单 → bar1(01-02) 开盘 10 建仓（avg_cost=10）
        # bar2(01-03) 开盘 9 加仓撮合价 9 → 回撤 10% > 5% 阻断
        bars = [
            {"date": d, "open": o, "close": c, "available": True}
            for d, o, c in zip(
                DATES3, [10.0, 10.0, 9.0], [10.0, 9.0, 9.0], strict=False
            )
        ]
        r = _run(
            {"AAA": bars},
            {"AAA": [1000, 2000, 2000]},
            risk=DrawdownGate(threshold=0.05),
        )
        sides = [t["side"] for t in r.trades]
        assert sides == ["buy"]  # 只有建仓那笔；加仓 1000 被阻断
        assert r.metrics["rejected"][0]["reason"] == "drawdown_gate"

    def test_no_drawdown_add_allowed(self):
        bars = [
            {"date": d, "open": 10.0, "close": 10.0, "available": True} for d in DATES3
        ]
        r = _run(
            {"AAA": bars},
            {"AAA": [1000, 2000, 2000]},
            risk=DrawdownGate(threshold=0.05),
        )
        assert len(r.metrics.get("rejected", [])) == 0
        assert len(r.trades) == 2  # 建仓 + 加仓 1000


class TestCircuitBreaker:
    """熔断：单日累计买额超阈值后阻断。"""

    def test_exceeded_daily_notional_blocks(self):
        # 阈值 2500；bar1(01-02) AAA 买 200 股=2000 放行（累计 2000<=2500）
        # → 同日 BBB 买 100 股=1000 累计 3000>2500 被熔断（sorted 顺序 AAA 先）
        r = _run(
            {"AAA": _bars(DATES3, 10.0), "BBB": _bars(DATES3, 10.0)},
            {"AAA": [0, 200, 200], "BBB": [0, 100, 0]},
            risk=CircuitBreaker(daily_notional=2500.0),
        )
        assert {t["security_id"] for t in r.trades} == {"AAA"}
        assert len(r.metrics["rejected"]) == 1
        ev = r.metrics["rejected"][0]
        assert ev["reason"] == "circuit_breaker"
        assert ev["security_id"] == "BBB"

    def test_next_day_reset(self):
        # 阈值 1500；bar2(01-03) BBB 买 200 股=2000>1500 自阻 → rejected
        # bar3(01-04) 换日计数归零 → CCC 买 150 股=1500 放行
        r = _run(
            {"AAA": _bars(DATES4), "BBB": _bars(DATES4), "CCC": _bars(DATES4)},
            {"AAA": [0, 0, 0, 0], "BBB": [0, 200, 0, 0], "CCC": [0, 0, 150, 0]},
            risk=CircuitBreaker(daily_notional=1500.0),
        )
        assert len(r.metrics["rejected"]) == 1
        assert r.metrics["rejected"][0]["reason"] == "circuit_breaker"
        assert {t["security_id"] for t in r.trades} == {"CCC"}


class TestNoChainRegression:
    """I-R2：无 risk_chain 与 A3 逐字节一致。"""

    def test_without_chain_identical(self):
        cfg_plain = {"targets": {"AAA": [1000, 0, 1000]}, "cash": 100000.0}
        r = PortfolioEngine().run(
            context=_ctx({"bars": {"AAA": _bars(DATES3)}}), strategy_config=cfg_plain
        )
        assert "rejected" not in r.metrics
        assert r.metrics == {}
        assert len(r.trades) == 2
        assert [t["side"] for t in r.trades] == ["buy", "sell", "buy"][:2]


class TestRejectRecording:
    """block 不进 trades/cancelled，只记 rejected（I-R3）。"""

    def test_blocked_order_records_rejected_only(self):
        r = _run(
            {"AAA": _bars(DATES3)},
            {"AAA": [5000, 5000, 5000]},
            risk=PositionCap(max_qty=1000),
        )
        assert len(r.trades) == 0
        assert len(r.cancelled) == 0
        assert len(r.metrics["rejected"]) == 1


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "UnknownPlugin"},
        {"type": "PositionCap"},
    ],
)
def test_declarative_risk_chain_rejects_invalid_plugin_configs(spec):
    with pytest.raises(ConfigurationError):
        build_risk_plugins([spec])
