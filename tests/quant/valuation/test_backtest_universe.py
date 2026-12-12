"""C16-1 / C16-3：回测样本清单与 PIT 隔离。"""
from __future__ import annotations

from quant.valuation.backtest_universe import (
    classify_run_for_backtest,
    expand_jobs,
    list_symbols,
    load_backtest_universe,
)


def test_universe_has_ten_symbols_and_asof_dates():
    data = load_backtest_universe()
    assert len(data.get("universe") or []) == 10
    assert len(data.get("asof_dates") or []) >= 3
    assert len(list_symbols()) == 10


def test_expand_jobs_is_symbol_times_dates():
    jobs = expand_jobs(tier="STRICT")
    data = load_backtest_universe()
    assert len(jobs) == len(data["universe"]) * len(data["asof_dates"])
    assert jobs[0]["valuation_date"] == jobs[0]["data_cutoff_date"]


def test_classify_excludes_pit_incomplete():
    out = classify_run_for_backtest(
        {
            "inputs": {"pit_status": "PIT_INCOMPLETE"},
            "backtest_eligibility": "EXCLUDED_PIT_INCOMPLETE",
            "data_quality": {"schema": {"status": "PASS"}},
        }
    )
    assert out["tier"] == "EXCLUDED"
    assert out["strict_ok"] is False


def test_classify_strict_when_pit_ok():
    out = classify_run_for_backtest(
        {
            "inputs": {"pit_status": "PIT_OK"},
            "backtest_eligibility": "STRICT",
            "data_quality": {"schema": {"status": "PASS"}},
        }
    )
    assert out["tier"] == "STRICT"
    assert out["strict_ok"] is True
