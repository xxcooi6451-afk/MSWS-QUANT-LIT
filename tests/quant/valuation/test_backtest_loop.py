"""C16 严格回测闭环。"""
from __future__ import annotations

from quant.valuation.backtest_loop import (
    build_job_coverage,
    normalize_observation,
    run_strict_backtest_loop,
)
from quant.valuation.sop import attach_sop


def test_normalize_run_excludes_pit_incomplete():
    raw = attach_sop(
        {
            "symbol": "600519",
            "data_cutoff_date": "2024-12-31",
            "inputs": {"pit_status": "PIT_INCOMPLETE", "shares": 1e8},
            "profit": {"P4_normalized": 1e8},
            "valuations": {},
            "hard_stops": [],
            "company_type": {"primary": "stable"},
        }
    )
    obs = normalize_observation({"run": raw, "actual_profit": 1.1e8})
    assert obs["tier"] == "EXCLUDED"


def test_strict_loop_scores_only_strict_and_reports(tmp_path):
    observations = [
        {
            "symbol": "600519",
            "asof": "2024-12-31",
            "bucket": "稳定消费",
            "tier": "STRICT",
            "pit_status": "PIT_OK",
            "forecast_profit": 1.0e8,
            "actual_profit": 0.95e8,
            "equity_bear": 1e9,
            "equity_base": 1.2e9,
            "equity_bull": 1.4e9,
            "actual_equity": 1.1e9,
        },
        {
            "symbol": "000792",
            "asof": "2024-12-31",
            "bucket": "周期制造",
            "tier": "EXCLUDED",
            "pit_status": "PIT_INCOMPLETE",
            "forecast_profit": 5e7,
            "actual_profit": 4e7,
        },
        {
            "symbol": "300750",
            "asof": "2023-12-29",
            "bucket": "成长制造",
            "tier": "STRICT",
            "pit_status": "PIT_OK",
            "forecast_profit": 2e8,
            "actual_profit": 2.2e8,
        },
    ]
    out = run_strict_backtest_loop(
        observations, write=True, out_dir=tmp_path, label="unit"
    )
    assert out["schema"] == "C16_strict_backtest_loop_v1"
    assert out["metrics"]["n_scored"] == 2
    assert out["metrics"]["n_skipped"] >= 1
    assert "稳定消费" in out["metrics"]["by_bucket"]
    assert "闭环覆盖" in out["report_markdown"]
    from pathlib import Path

    assert out.get("report_path")
    assert Path(out["report_path"]).is_file()
    assert out.get("json_path")
    assert Path(out["json_path"]).is_file()


def test_job_coverage_counts_missing():
    cov = build_job_coverage(
        [{"symbol": "600519", "asof": "2024-12-31"}],
        tier="STRICT",
    )
    assert cov["jobs_n"] > 1
    assert cov["covered_n"] >= 1
    assert cov["missing_n"] == cov["jobs_n"] - cov["covered_n"]
