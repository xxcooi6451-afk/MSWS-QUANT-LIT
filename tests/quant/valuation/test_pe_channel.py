"""Stage C：历史/分位 PE 通道。"""
from __future__ import annotations

from quant.valuation.pe_channel import (
    apply_channel_to_pe_model,
    build_pe_channel,
    collect_pe_samples,
)
from quant.valuation.report import render_markdown


def test_insufficient_samples_keep_type_base():
    ch = build_pe_channel(
        {"pe_ratio": 15.0},
        {"calibration_status": "uncalibrated"},
        type_base_pe=18.0,
        min_samples=5,
    )
    assert ch["status"] == "INSUFFICIENT"
    assert ch["suggested_base_pe"] == 18.0
    assert ch["review_required"] is True


def test_channel_percentiles_and_suggested():
    samples = [10, 12, 14, 16, 18, 20, 22]
    ch = build_pe_channel(
        {"pe_history": samples},
        {"calibration_status": "uncalibrated", "channel_min_samples": 5},
        type_base_pe=18.0,
    )
    assert ch["status"] == "OK"
    assert ch["p50"] == 16.0
    assert ch["p25"] < ch["p50"] < ch["p75"]
    assert abs(ch["suggested_base_pe"] - (0.5 * 16 + 0.5 * 18)) < 1e-9


def test_apply_channel_optional_scale():
    pe = {
        "status": "PASS",
        "applicability": "A",
        "scenarios": {
            "base": {"pe": 18.0, "profit": 1e8, "equity_value": 1.8e9},
            "bear": {"pe": 13.5, "profit": 1e8, "equity_value": 1.35e9},
        },
    }
    ch = build_pe_channel(
        {"pe_history": [10, 12, 14, 16, 18, 20, 22]},
        {"calibration_status": "calibrated"},
        type_base_pe=18.0,
    )
    out = apply_channel_to_pe_model(pe, ch, use_suggested=True)
    assert out["pe_channel"]["status"] == "OK"
    assert abs(out["scenarios"]["base"]["pe"] - ch["suggested_base_pe"]) < 1e-6


def test_report_shows_pe_channel():
    md = render_markdown(
        {
            "symbol": "600000",
            "company": {"symbol": "600000"},
            "inputs": {"pit_status": "PIT_OK"},
            "profit": {"P4_normalized": 1e8},
            "versions": {},
            "valuations": {
                "PE": {
                    "status": "PASS",
                    "calibration_status": "uncalibrated",
                    "review_required": True,
                    "review_flag": "REVIEW_REQUIRED",
                    "parameter_source": "test",
                    "scenarios": {
                        "base": {"pe": 18, "profit": 1e8, "equity_value": 1.8e9}
                    },
                    "pe_channel": {
                        "status": "OK",
                        "sample_count": 7,
                        "p25": 12,
                        "p50": 16,
                        "p75": 20,
                        "suggested_base_pe": 17,
                    },
                }
            },
            "reverse": {},
            "risks": [],
            "run_id": "val_pech",
        }
    )
    assert "PE 通道" in md
    assert "p25/p50/p75" in md


def test_collect_merges_peers_and_history():
    xs = collect_pe_samples(
        {"pe_history": [10, 12], "pe_ratio": 11},
        {"peer_samples": [14, 16]},
    )
    assert sorted(xs) == [10, 11, 12, 14, 16]
