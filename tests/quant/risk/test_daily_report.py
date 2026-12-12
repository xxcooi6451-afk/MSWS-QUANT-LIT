"""Daily risk report (plan 6.3: 风控指标进日报)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.risk.daily_report import (
    RiskDailyReport,
    build_daily_risk_report,
    write_daily_risk_report,
)


@pytest.fixture()
def report_dir():
    root = Path(__file__).resolve().parent / "_risk_report_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _returns(n: int = 400, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-02", periods=n, freq="B")
    return pd.Series(rng.normal(0.0004, 0.012, n), index=index)


def test_report_contains_var_cvar_and_risk_metrics():
    report = build_daily_risk_report(
        _returns(),
        weights={"600519": 0.6, "000001": 0.4},
        portfolio_value=2_000_000,
    )
    assert isinstance(report, RiskDailyReport)
    assert set(report.var) == {"0.95", "0.99"}
    assert set(report.cvar) == {"0.95", "0.99"}
    assert all(value > 0 for value in report.var.values())
    # CVaR is at least as large as VaR at the same level
    assert report.cvar["0.95"] >= report.var["0.95"] - 1e-12
    assert report.annualized_volatility > 0
    assert report.max_drawdown <= 0
    assert report.weights == {"600519": 0.6, "000001": 0.4}
    assert report.observations == 400


def test_var_limit_breach_is_flagged():
    strict = build_daily_risk_report(_returns(), var_limit=0.0001)
    assert strict.breaches
    assert "exceeds limit" in strict.breaches[0]

    loose = build_daily_risk_report(_returns(), var_limit=1.0)
    assert loose.breaches == []


def test_report_serialisation_and_export(report_dir):
    report = build_daily_risk_report(
        _returns(), weights={"600519": 1.0}, turnover=0.25, var_limit=0.0001
    )
    payload = report.to_dict()
    assert payload["as_of"]
    assert payload["turnover"] == pytest.approx(0.25)
    assert payload["breaches"]

    written = write_daily_risk_report(report, report_dir / "risk.json")
    assert len(written) == 2
    stored = json.loads((report_dir / "risk.json").read_text(encoding="utf-8"))
    assert stored["var"] == payload["var"]

    markdown = (report_dir / "risk.md").read_text(encoding="utf-8")
    assert "每日风控日报" in markdown
    assert "VaR / CVaR" in markdown
    assert "600519" in markdown
    assert "限额警示" in markdown


def test_empty_returns_raise():
    with pytest.raises(ValueError):
        build_daily_risk_report(pd.Series(dtype=float))


def test_confidence_levels_are_configurable():
    report = build_daily_risk_report(_returns(), confidence_levels=(0.90,))
    assert set(report.var) == {"0.90"}
    assert report.cvar["0.90"] >= report.var["0.90"] - 1e-12
