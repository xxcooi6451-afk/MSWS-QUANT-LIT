"""延续裁决：单日资金特征与天梯辅证（不改裁决优先级）。"""
from __future__ import annotations

from quant.analysis.theme_continuation import (
    VERDICT_CONTINUE,
    VERDICT_DAY_TRIP,
    compute_continuation_score,
    derive_radar_fund_features,
    label_continuation_verdict,
    ladder_confirm_strength,
)


def test_derive_fund_features_inflow_vs_divergence():
    ok = derive_radar_fund_features(
        net_inflow=3e8, large_force=1.5e8, pct=4.0,
    )
    assert ok["fund_available"] is True
    assert ok["fund_cons"] >= 0.55
    assert ok["fund_struct"] >= 0.55
    assert ok["fund_pos_streak"] == 1

    diverge = derive_radar_fund_features(
        net_inflow=2e8, large_force=-1e8, pct=1.0,
    )
    assert diverge["fund_struct"] < 0.40
    assert diverge["fund_cons"] >= 0.55


def test_ladder_confirm_strength_bounds():
    weak = ladder_confirm_strength(height=1, seal=2, total_height=3, promote_rate=10)
    strong = ladder_confirm_strength(
        height=4, seal=14, total_height=30, promote_rate=50
    )
    assert 0 <= weak <= 1
    assert 0 <= strong <= 1
    assert strong > weak


def test_verdict_priority_unchanged_with_ladder_kwargs():
    """天梯辅证只写原因，不改变一日游/延续门槛。"""
    day = label_continuation_verdict(
        tag="新晋",
        streak=1,
        lifecycle="ignite",
        fund_cons=0.30,
        fund_struct=0.35,
        fund_fmom=0.5,
        fund_align=0.3,
        fund_pos_streak=1,
        fund_available=True,
        net_inflow_hist=[2e8],
        large_force_hist=[-1e8],
        height=5,
        seal=20,
        total_height=40,
        promote_rate=50,
    )
    assert day["continuation_verdict"] == VERDICT_DAY_TRIP
    assert day["continuation_score"] <= 35.0

    cont = label_continuation_verdict(
        tag="连续",
        streak=3,
        lifecycle="ignite",
        fund_cons=0.60,
        fund_struct=0.55,
        fund_fmom=0.5,
        fund_align=0.50,
        fund_pos_streak=2,
        fund_available=True,
        net_inflow_hist=[1e8, 1e8, 2e8],
        large_force_hist=[0.5e8, 0.6e8, 1e8],
        height=3,
        seal=12,
        total_height=25,
        promote_rate=45,
    )
    assert cont["continuation_verdict"] == VERDICT_CONTINUE
    assert "天梯" in cont["continuation_reason"]


def test_derive_fund_features_accepts_a_single_large_order_bucket():
    features = derive_radar_fund_features(
        net_inflow=3e8,
        super_inflow=1e8,
    )

    assert features["large_force"] == 1e8
    assert features["large_force_hist"] == [1e8]


def test_zero_ladder_strength_preserves_legacy_score_weights():
    kwargs = {
        "streak": 3,
        "fund_cons": 0.60,
        "fund_struct": 0.55,
        "fund_fmom": 0.50,
        "fund_align": 0.50,
    }

    assert compute_continuation_score(**kwargs) == 57.0
    assert compute_continuation_score(**kwargs, ladder_n=0.0) == 57.0
