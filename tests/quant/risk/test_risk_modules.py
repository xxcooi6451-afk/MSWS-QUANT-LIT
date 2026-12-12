"""Tests for VaR, stress testing, correlation monitoring, and money management."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.risk.correlation_monitor import CorrelationMonitor
from quant.risk.money_management import (
    CPPI,
    FixedFractional,
    KellyCriterion,
    RiskParity,
    VolatilityTargeting,
    create_money_manager,
    position_size,
)
from quant.risk.stress_testing import ScenarioType, StressScenario, StressTestEngine
from quant.risk.var_engine import VaREngine, VaRMethod


def _returns(n: int = 1000, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0005, 0.015, n))


# -- VaR ---------------------------------------------------------------------

def test_var_historical_positive_and_cvar_ge_var() -> None:
    engine = VaREngine(_returns())
    res = engine.compute_var(0.95, 1, VaRMethod.HISTORICAL)
    assert res.var > 0
    assert res.cvar >= res.var          # expected shortfall >= VaR
    assert res.var_amount == pytest.approx(res.var * res.portfolio_value)


def test_var_parametrics() -> None:
    engine = VaREngine(_returns())
    for m in (VaRMethod.PARAMETRIC_NORMAL, VaRMethod.CORNISH_FISHER):
        res = engine.compute_var(0.99, 1, m)
        assert res.var > 0
    t_res = engine.compute_var(0.95, 1, VaRMethod.PARAMETRIC_T)
    assert t_res.var > 0


def test_var_horizon_scaling() -> None:
    engine = VaREngine(_returns())
    v1 = engine.compute_var(0.95, 1, VaRMethod.HISTORICAL).var
    v10 = engine.compute_var(0.95, 10, VaRMethod.HISTORICAL).var
    assert v10 > v1     # longer horizon -> larger VaR


def test_var_backtest_runs() -> None:
    engine = VaREngine(_returns(600))
    bt = engine.backtest(0.95, method=VaRMethod.HISTORICAL, window=250)
    assert bt.n_observations > 0
    assert 0 <= bt.exception_rate <= 1
    assert bt.traffic_light in {"GREEN", "YELLOW", "RED"}


def test_var_multiple_horizons_table() -> None:
    engine = VaREngine(_returns(500))
    table = engine.compute_multiple_horizons(horizons=[1, 5], confidence_levels=[0.95])
    assert len(table) >= 2
    assert {"horizon", "confidence", "var"}.issubset(table.columns)


# -- Stress testing ----------------------------------------------------------

def _stress_engine() -> StressTestEngine:
    weights = {"AAA": 0.5, "BBB": 0.5}
    rng = np.random.default_rng(11)
    dates = pd.date_range("2023-01-02", periods=250, freq="B")
    asset_returns = pd.DataFrame(
        rng.normal(0, 0.01, (250, 2)), index=dates, columns=["AAA", "BBB"]
    )
    factor_exposures = {"AAA": {"equity": 1.0}, "BBB": {"equity": 0.8}}
    factor_returns = pd.DataFrame({"equity": rng.normal(0, 0.01, 250)}, index=dates)
    return StressTestEngine(
        1_000_000.0, weights, asset_returns,
        factor_exposures=factor_exposures, factor_returns=factor_returns,
    )


def test_stress_historical_scenarios_produce_losses() -> None:
    engine = _stress_engine()
    results = engine.run_historical_scenarios()
    assert len(results) >= 3
    # GFC scenario equity shock -50% -> portfolio loss on equity beta.
    gfc = next((r for r in results if "GFC" in r.scenario_name), None)
    assert gfc is not None
    assert gfc.loss_pct > 0


def test_stress_worst_scenarios_sorted() -> None:
    engine = _stress_engine()
    results = engine.run_historical_scenarios() + engine.run_hypothetical_scenarios()
    worst = engine.get_worst_scenarios(results, top_n=3)
    losses = [w.loss_pct for w in worst]
    assert losses == sorted(losses, reverse=True)


def test_stress_custom_scenario() -> None:
    engine = _stress_engine()
    sc = StressScenario(
        name="TEST", type=ScenarioType.HYPOTHETICAL, description="custom",
        shocks={"equity": -0.10},
    )
    res = engine.run_scenarios([sc])[0]
    assert res.scenario_name == "TEST"
    assert pytest.approx(res.pnl_pct, rel=0.5) == -0.09   # weighted equity beta


def test_stress_report_dataframe() -> None:
    engine = _stress_engine()
    results = engine.run_hypothetical_scenarios()
    report = engine.generate_report(results)
    assert len(report) == len(results)
    assert "Scenario" in report.columns


def test_stress_liquidity() -> None:
    engine = _stress_engine()
    res = engine.run_liquidity_stress(
        position_sizes={"AAA": 100_000, "BBB": 50_000},
        avg_daily_volume={"AAA": 1_000_000, "BBB": 500_000},
        participation_rates=[0.10],
    )
    assert len(res) == 1
    assert res[0].pnl <= 0


# -- Correlation monitoring --------------------------------------------------

def test_correlation_matrix_properties() -> None:
    rng = np.random.default_rng(21)
    dates = pd.date_range("2023-01-02", periods=200, freq="B")
    returns = pd.DataFrame(rng.normal(0, 0.01, (200, 5)), index=dates, columns=list("ABCDE"))
    monitor = CorrelationMonitor(returns, window=60)
    corr = monitor.compute_correlation()
    m = corr.matrix
    assert m.shape == (5, 5)
    assert np.allclose(np.diag(m.values), 1.0)
    assert np.allclose(m.values, m.values.T, atol=1e-9)


def test_correlation_risk_budget_sums_to_one() -> None:
    rng = np.random.default_rng(22)
    dates = pd.date_range("2023-01-02", periods=150, freq="B")
    returns = pd.DataFrame(rng.normal(0, 0.01, (150, 4)), index=dates, columns=list("WXYZ"))
    monitor = CorrelationMonitor(returns)
    budget = monitor.correlation_risk_budget()
    assert set(budget) == set("WXYZ")
    assert abs(sum(budget.values()) - 1.0) < 1e-6


def test_correlation_dashboard() -> None:
    rng = np.random.default_rng(23)
    dates = pd.date_range("2023-01-02", periods=150, freq="B")
    returns = pd.DataFrame(rng.normal(0, 0.01, (150, 4)), index=dates, columns=list("PQRS"))
    dash = CorrelationMonitor(returns).get_correlation_dashboard()
    assert "avg_correlation" in dash
    assert -1.0 <= dash["min_correlation"] <= dash["max_correlation"] <= 1.0


# -- Money management --------------------------------------------------------

def test_fixed_fractional_risk_sizing() -> None:
    mm = FixedFractional(risk_pct=0.02, max_position_pct=1.0)
    res = mm.calculate_position_size(equity=1_000_000, entry_price=100, stop_price=95)
    # Risk 2% = 20,000; risk/share = 5 -> 4,000 shares -> 400,000 notional (40%).
    assert res.size_units == pytest.approx(4000, rel=0.01)
    assert res.size_pct == pytest.approx(0.4, rel=0.01)


def test_kelly_position_size() -> None:
    kc = KellyCriterion(win_rate=0.6, avg_win=0.15, avg_loss=0.05, fraction=0.25)
    res = kc.calculate_position_size(1_000_000, 100)
    # Full Kelly = 0.6 - 0.4/3 = 0.4667; quarter = 0.1167.
    assert 0 < res.size_pct < 0.2


def test_volatility_targeting() -> None:
    rng = np.random.default_rng(31)
    rets = rng.normal(0, 0.01, 100)
    vt = VolatilityTargeting(target_annual_vol=0.15, lookback_period=20)
    res = vt.calculate_position_size(1_000_000, 100, returns=rets)
    assert res.size_pct > 0


def test_cppi_allocation() -> None:
    cppi = CPPI(floor_pct=0.80, multiplier=4.0)
    cppi.reset(1_000_000)
    res = cppi.calculate_position_size(1_050_000, 100)
    # cushion = (1.05M - 0.8M)/1.05M; allocation = 4*cushion
    assert 0.0 <= res.size_pct <= 1.0


def test_risk_parity_sizing() -> None:
    rng = np.random.default_rng(32)
    rets = rng.normal(0, 0.01, 120)
    rp = RiskParity(target_risk_pct=0.10, lookback_period=60)
    res = rp.calculate_position_size(1_000_000, 100, returns=rets)
    assert res.size_pct >= 0


def test_money_manager_factory() -> None:
    mm = create_money_manager("kelly", win_rate=0.55, avg_win=0.1, avg_loss=0.05, fraction=0.5)
    res = mm.calculate_position_size(1_000_000, 100)
    assert 0 <= res.size_pct <= 1


def test_legacy_position_size() -> None:
    pct = position_size({"win_rate": 0.6, "avg_win": 0.15, "avg_loss": 0.05, "fraction": 0.25})
    assert 0 < pct < 1


def test_kelly_rejects_bad_winrate() -> None:
    kc = KellyCriterion(win_rate=0.5, avg_win=0.1, avg_loss=0.05)
    with pytest.raises(ValueError):
        kc.calculate_position_size(1_000_000, 100, win_rate=1.5)
