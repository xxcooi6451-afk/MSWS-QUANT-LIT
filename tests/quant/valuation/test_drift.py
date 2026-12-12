"""Stage D / C12-3：run / 预测 / 失效监控。"""
from __future__ import annotations

from quant.valuation.drift import (
    attach_invalidation_monitor,
    build_invalidation_monitor,
    compare_forecast_revisions,
    compare_runs,
)
from quant.valuation.report import render_markdown


def test_compare_runs_flags_equity_and_hash_drift():
    before = {
        "run_id": "val_a",
        "versions": {"parameter_hash": "p1", "input_hash": "i1"},
        "cross_validation": {"primary": {"equity_value": 1e9}},
    }
    after = {
        "run_id": "val_b",
        "versions": {"parameter_hash": "p2", "input_hash": "i1"},
        "cross_validation": {"primary": {"equity_value": 1.3e9}},
    }
    out = compare_runs(before, after, equity_warn_pct=0.15)
    assert out["status"] == "WARN"
    assert "PARAMETER_HASH_CHANGED" in out["flags"]
    assert "EQUITY_DRIFT" in out["flags"]
    assert abs(out["equity_delta_pct"] - 0.3) < 1e-9


def test_forecast_downgrade_flag():
    old = {"scenarios": {"base": {"np": 100.0}}}
    new = {"scenarios": {"base": {"np": 80.0}}}
    out = compare_forecast_revisions(old, new, np_warn_pct=0.10)
    assert out["status"] == "WARN"
    assert "FORECAST_DOWNGRADE" in out["flags"]


def test_gross_margin_and_revenue_deterioration():
    old = {
        "scenarios": {
            "base": {"np": 100.0, "gross_margin": 0.40, "revenue": 1000.0}
        }
    }
    new = {
        "scenarios": {
            "base": {"np": 95.0, "gross_margin": 0.30, "revenue": 800.0}
        }
    }
    out = compare_forecast_revisions(old, new, np_warn_pct=0.20, gm_warn_pp=3.0)
    assert "GROSS_MARGIN_DETERIORATION" in out["flags"]
    assert "REVENUE_DOWNGRADE" in out["flags"]


def test_invalidation_monitor_bundle_and_attach():
    before = {
        "run_id": "val_old",
        "symbol": "600519",
        "versions": {"parameter_hash": "p1", "input_hash": "i1"},
        "cross_validation": {"primary": {"equity_value": 1e9}},
        "forecast": {
            "scenarios": {"base": {"np": 100.0, "gross_margin": 35.0}}
        },
        "financial_quality": {"status": "PASS"},
        "inputs": {"pit_status": "PIT_OK"},
        "hard_stops": [],
    }
    after = {
        "run_id": "val_new",
        "symbol": "600519",
        "versions": {"parameter_hash": "p1", "input_hash": "i2"},
        "cross_validation": {"primary": {"equity_value": 0.7e9}},
        "forecast": {
            "scenarios": {"base": {"np": 70.0, "gross_margin": 28.0}}
        },
        "financial_quality": {"status": "HOLD"},
        "inputs": {"pit_status": "PIT_INCOMPLETE"},
        "hard_stops": ["WACC_LE_G"],
        "risks": [],
        "compute_status": "SUCCESS",
        "review_status": "DRAFT",
    }
    mon = build_invalidation_monitor(before, after)
    assert mon["status"] == "WARN"
    assert "FORECAST_DOWNGRADE" in mon["invalidation_triggers"]
    assert "GROSS_MARGIN_DETERIORATION" in mon["invalidation_triggers"]
    assert "QUALITY_DETERIORATION" in mon["flags"] or "QUALITY_DETERIORATION" in mon[
        "invalidation_triggers"
    ]

    attach_invalidation_monitor(after, before)
    assert after["invalidation_monitor"]["status"] == "WARN"
    assert any(r.get("risk_id") == "R_INVALIDATION_MONITOR" for r in after["risks"])
    md = render_markdown(after)
    assert "重跑失效监控" in md
