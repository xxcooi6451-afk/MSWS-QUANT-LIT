"""Stage D：参数校准跑批。"""
from __future__ import annotations

from quant.valuation.calibrate import (
    run_calibration_batch,
    suggest_ev_ebitda_multiple,
    suggest_pe_bases,
)


def test_suggest_pe_bases_updates_when_enough_samples():
    samples = {
        "stable": [14, 15, 16, 17, 18, 19, 20],
        "growth": [22, 24, 26, 28, 30, 32, 34],
        "cyclical": [8, 9, 10, 11, 12, 13, 14],
    }
    out = suggest_pe_bases(
        samples,
        {"stable_base": 18.0, "growth_base": 28.0, "cyclical_base": 12.0},
        min_samples=5,
    )
    assert out["status"] == "PASS"
    assert out["suggestions"]["stable_base"]["channel_status"] == "OK"
    assert out["proposed_pe_cfg"]["stable_base"] != 18.0 or out["suggestions"][
        "stable_base"
    ]["suggested"] is not None
    assert out["calibration_status_if_applied"].endswith("pending_approval")


def test_suggest_pe_insufficient_keeps_current():
    out = suggest_pe_bases(
        {"stable": [15.0, 16.0]},
        {"stable_base": 18.0},
        min_samples=5,
    )
    row = out["suggestions"]["stable_base"]
    assert row["channel_status"] in ("INSUFFICIENT", "N/A")
    assert out["proposed_pe_cfg"].get("stable_base") == 18.0


def test_ev_ebitda_median_suggestion():
    out = suggest_ev_ebitda_multiple(
        [6, 7, 8, 9, 10, 11, 12],
        {"multiple": 8.0},
        min_samples=5,
    )
    assert out["status"] == "OK"
    assert out["suggested"] == 9.0
    assert out["proposed_cfg"]["multiple"] == 9.0


def test_calibration_batch_can_propose_pending_change(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    batch = run_calibration_batch(
        current_params={
            "system": {"parameter_version": "2026.12"},
            "valuation": {
                "pe": {
                    "stable_base": 18.0,
                    "growth_base": 28.0,
                    "cyclical_base": 12.0,
                    "calibration_status": "uncalibrated",
                },
                "ev_ebitda": {"multiple": 8.0, "calibration_status": "uncalibrated"},
            },
        },
        pe_samples_by_type={
            "stable": [14, 15, 16, 17, 18, 19, 20],
        },
        ev_ebitda_samples=[6, 7, 8, 9, 10],
        author="lab",
        propose_change=True,
        min_samples=5,
    )
    ch = batch["parameter_change"]
    assert ch is not None
    assert ch["status"] == "PENDING"
    assert ch["diff"]
    assert "禁止未审批" in batch["note"] or "待审批" in (ch.get("note") or "")
