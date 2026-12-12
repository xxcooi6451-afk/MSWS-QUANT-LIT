"""Tests for implied operating requirements (C10) and consistency checks (C4-2)."""
from __future__ import annotations

from quant.valuation.checks import apply_checks_to_data_quality, run_consistency_checks
from quant.valuation.implied import (
    enrich_reverse_with_implied,
    run_implied_operating_requirements,
)


def test_consistency_bs_and_cfo_hold():
    out = run_consistency_checks(
        {
            "debt_to_asset": 80.0,
            "equity_to_asset_pct": 10.0,  # 90 != 100 → WARN
            "cfo_to_np_pct": 20.0,
            "np_parent": 1e8,
        }
    )
    assert out["status"] == "HOLD"
    ids = {f["check_id"]: f["severity"] for f in out["findings"]}
    assert ids["BS_IDENTITY"] == "WARN"
    assert ids["CFO_VS_NP"] == "HOLD"

    dq = apply_checks_to_data_quality(
        {"status": "PASS", "warnings": []}, out
    )
    assert dq["status"] == "HOLD"
    assert any("勾稽HOLD" in w for w in dq["warnings"])
    assert any("勾稽WARN" in w for w in dq["warnings"])


def test_implied_chain_and_unrealizable():
    # 市值很高 → 隐含利润高 → 收入/产能需求超出 max_util
    implied = run_implied_operating_requirements(
        market_cap=1e12,
        assumed_pe=10.0,
        profit={"P4_normalized": 1e9},
        metrics={"net_margin_pct": 10.0},
        forecast={"anchor": {"rev0": 1e10}},
        max_utilization=0.95,
    )
    assert implied["status"] == "PASS"
    assert implied["implied_revenue"] == 1e12
    assert implied["implied_volume_index"] == 100.0
    assert implied["realizability"] == "UNREALIZABLE"
    assert implied["feasibility_label"] == "不可实现"
    assert any("产能约束失败" in w for w in implied["warnings"])
    assert len(implied["chain"]) >= 5

    rev = enrich_reverse_with_implied(
        {"status": "PASS", "implied_profit": 1e11},
        implied,
    )
    assert rev["feasibility_label"] == "不可实现"
    assert rev["implied_ops"]["model_code"] == "IMPLIED_OPS"


def test_implied_feasible_when_near_base():
    implied = run_implied_operating_requirements(
        market_cap=1e10,
        assumed_pe=10.0,
        profit={"P4_normalized": 1e9},
        metrics={"net_margin_pct": 10.0},
        forecast={"anchor": {"rev0": 1e10}},
        max_utilization=0.95,
    )
    # profit=1e9; rev=1e10; volume=1.0; need=1.0 > 0.95 → still unrealizable
    # Use slightly lower market so need <= 0.95
    implied2 = run_implied_operating_requirements(
        market_cap=9e9,
        assumed_pe=10.0,
        profit={"P4_normalized": 1e9},
        metrics={"net_margin_pct": 10.0},
        forecast={"anchor": {"rev0": 1e10}},
        max_utilization=0.95,
    )
    assert implied2["realizability"] == "FEASIBLE"
    assert implied["realizability"] == "UNREALIZABLE"
