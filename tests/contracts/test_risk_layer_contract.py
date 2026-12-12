"""风控层跨模块契约（plan 6.3 / 2.2 覆盖率补齐）。

`quant/risk` 此前几乎没有契约测试覆盖。这里只断言**跨模块边界**上的行为，
而不是重复 tests/quant 里已有的单元测试：

1. 仓位规模（risk）→ A 股整手建仓（portfolio）：sizing 结果必须能落到 100 股整手、
   且不超资金；
2. VaR 引擎 ↔ 风控日报：两处口径必须一致（日报不得自行解释 VaR）；
3. 熔断器状态机：CLOSED → OPEN → HALF_OPEN → CLOSED 的对外契约；
4. breach（risk）→ 告警通道（services）：严重级别与去重键形状稳定。
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.target_position import build_targets
from quant.risk.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerOpenError,
    CircuitState,
)
from quant.risk.daily_report import build_daily_risk_report
from quant.risk.money_management import create_money_manager
from quant.risk.risk_alerting import dispatch_daily_risk_report
from quant.risk.var_engine import VaREngine
from quant.services.alerting import AlertChannel, AlertManager, AlertMessage

EQUITY = 1_000_000.0
ENTRY = 25.0
STOP = 23.0


def _returns(n: int = 260, seed: int = 11) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0004, 0.011, n)


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("fixed_fractional", {"risk_pct": 0.02, "max_position_pct": 0.30}),
        ("kelly", {"win_rate": 0.55, "avg_win": 0.10, "avg_loss": 0.05,
                   "fraction": 0.25, "max_position_pct": 0.30}),
        ("volatility_targeting", {"target_annual_vol": 0.15, "max_leverage": 1.0}),
        ("cppi", {"floor_pct": 0.80, "multiplier": 4.0}),
        ("risk_parity", {"target_risk_pct": 0.10}),
    ],
)
def test_sizing_output_is_lot_compatible_with_portfolio(method, params):
    manager = create_money_manager(method, **params)
    result = manager.calculate_position_size(
        EQUITY, ENTRY, STOP, returns=_returns()
    )

    assert 0.0 <= result.size_pct <= 1.0
    assert result.size_units >= 0.0
    assert result.metadata  # 每种方法都要说明自己是谁

    # risk → portfolio 交接：权重必须能直接落成 A 股整手且不超资金
    targets = build_targets(
        {"600519": result.size_pct}, {"600519": ENTRY}, EQUITY, lot_size=100
    )
    qty = targets["600519"]
    assert qty % 100 == 0
    assert qty * ENTRY <= EQUITY + 1e-6


def test_var_engine_and_daily_report_use_the_same_calibration():
    series = pd.Series(_returns())
    engine_var = VaREngine(series).compute_var(confidence_level=0.95)
    report = build_daily_risk_report(series, confidence_levels=(0.95,))

    assert report.var["0.95"] == pytest.approx(engine_var.var, rel=1e-12)
    assert report.cvar["0.95"] == pytest.approx(engine_var.cvar, rel=1e-12)


def test_circuit_breaker_state_machine_contract():
    breaker = CircuitBreaker(
        "risk-contract",
        CircuitBreakerConfig(
            failure_threshold=2, success_threshold=1, timeout_seconds=0.01
        ),
    )

    def boom():
        raise RuntimeError("upstream down")

    assert breaker.state is CircuitState.CLOSED
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(boom)
    assert breaker.state is CircuitState.OPEN

    # OPEN 期间调用被拒（除非配置了 fallback）
    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "should not run")
    assert breaker.stats.rejected_calls == 1

    # 冷却后进入 HALF_OPEN，成功足够多次则回到 CLOSED
    time.sleep(0.02)
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state is CircuitState.CLOSED
    assert breaker.stats.failed_calls == 2


class _RecordingChannel(AlertChannel):
    name = "recording"

    def __init__(self):
        super().__init__(min_severity="info")
        self.sent: list[AlertMessage] = []

    def send(self, message: AlertMessage) -> bool:
        if not self.accepts(message):
            return False
        self.sent.append(message)
        return True


def test_risk_breach_reaches_the_alerting_contract():
    report = build_daily_risk_report(
        pd.Series(_returns()), var_limit=0.0  # any positive VaR breaches
    )
    assert report.breaches

    channel = _RecordingChannel()
    records = dispatch_daily_risk_report(report, AlertManager(channels=[channel]))

    assert len(records) == 1
    assert channel.sent[0].severity == "critical"
    assert channel.sent[0].key.startswith(f"risk_breach:{report.as_of}:")
    assert channel.sent[0].metadata["as_of"] == report.as_of
