"""Hard-stop and compute_status contract tests (C12)."""
from __future__ import annotations

from quant.valuation.engine import _compute_status, _hard_stops
from quant.valuation.models import run_dcf_simple, run_pe_scenarios
from quant.valuation.risks import (
    collect_hard_stops,
    finalize_risks,
    hard_stops_block_compute,
)


def test_hold_data_quality_blocks_compute():
    status = _compute_status(
        {"status": "HOLD"},
        {"status": "PASS"},
        {"status": "PASS"},
        {"status": "N/A"},
        {"status": "PASS"},
    )
    assert status == "BLOCKED"


def test_wacc_le_g_is_hard_stop():
    dcf = run_dcf_simple({"P4_normalized": 1e8}, {"wacc": 0.03, "g": 0.05, "years": 5})
    assert dcf["status"] == "N/A"
    assert "E008" in dcf["reason"]
    stops = _hard_stops(
        {"status": "PASS"},
        {"status": "PASS"},
        {"DCF": dcf, "PE": {"status": "PASS"}},
        {},
    )
    assert "WACC_LE_G" in stops
    # 模型级硬停止不单独拉高整票 BLOCKED
    assert hard_stops_block_compute(stops) is False


def test_negative_p4_pe_blocked_not_pass():
    pe = run_pe_scenarios(
        {"P4_normalized": -1.0},
        "稳定成熟型",
        {"stable_base": 18},
    )
    assert pe["status"] == "N/A"
    stops = _hard_stops(
        {"status": "PASS"},
        {"status": "PASS"},
        {"PE": pe, "DCF": {}},
        {},
    )
    assert "NEG_PROFIT_PE_BLOCKED" in stops


def test_cache_stale_hard_stop_blocks_compute():
    stops = collect_hard_stops(
        {"status": "PASS"},
        {"status": "PASS"},
        {"PE": {"status": "PASS"}, "DCF": {}},
        {"hard_stops": ["CACHE_STALE"], "close": 10.0, "shares": 1e8},
    )
    assert "CACHE_STALE" in stops
    assert hard_stops_block_compute(stops) is True
    status = _compute_status(
        {"status": "PASS"},
        {"status": "PASS"},
        {"status": "PASS"},
        {"status": "N/A"},
        {"status": "PASS"},
        hard_stops=stops,
    )
    assert status == "BLOCKED"


def test_shares_mcap_unverified_hard_stop():
    stops = collect_hard_stops(
        {"status": "PASS"},
        {"status": "PASS"},
        {"PE": {"status": "PASS"}},
        {"close": 10.0},  # 无 shares / market_cap
    )
    assert "SHARES_MCAP_UNVERIFIED" in stops
    assert hard_stops_block_compute(stops) is True


def test_risks_non_offsettable_tiers():
    risks, policy = finalize_risks(
        [
            {
                "risk_id": "R_STOP_CACHE_STALE",
                "risk_type": "硬停止",
                "severity": "HIGH",
                "evidence": "CACHE_STALE",
            },
            {
                "risk_id": "R_GROWTH",
                "risk_type": "一般提示",
                "severity": "INFO",
                "evidence": "增速高",
            },
        ],
        ["CACHE_STALE"],
    )
    assert policy["non_offsettable"] is True
    assert policy["veto_count"] >= 1
    by_id = {r["risk_id"]: r for r in risks}
    assert by_id["R_STOP_CACHE_STALE"]["tier"] == "VETO"
    assert by_id["R_STOP_CACHE_STALE"]["offsettable"] is False
    assert by_id["R_GROWTH"]["tier"] == "INFO"
    # VETO 排在 INFO 前
    assert risks[0]["tier"] == "VETO"
