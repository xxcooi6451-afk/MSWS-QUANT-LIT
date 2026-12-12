"""P2：角色 / 分化 / 四通道 / 风险 / 编排。"""
from __future__ import annotations

from quant.theme.candidates.industry_chain_candidates import (
    discover_industry_chain_candidates,
)
from quant.theme.candidates.limitup_candidates import discover_limitup_candidates
from quant.theme.candidates.low_position_candidates import (
    discover_low_position_candidates,
)
from quant.theme.candidates.pool import merge_candidate_pool
from quant.theme.candidates.trend_candidates import discover_trend_candidates
from quant.theme.risk.theme_risk import apply_risk_to_pool, assess_candidate_risk
from quant.theme.structure.theme_diffusion import analyze_structure_diffusion
from quant.theme.structure.theme_roles import (
    ROLE_CAPACITY_CORE,
    ROLE_LIMITUP_LEADER,
    classify_theme_roles,
)


def _stocks():
    return [
        {
            "code": "600519",
            "name": "龙头A",
            "lbts": 3,
            "amount_wan": 80000,
            "turnover_pct": 12,
            "pct_chg": 10,
            "first_limit_rank": 1,
        },
        {
            "code": "000001",
            "name": "中军B",
            "lbts": 1,
            "amount_wan": 120000,
            "turnover_pct": 8,
            "pct_chg": 6,
            "ma_align": True,
            "rs": 70,
            "drawdown": 0.1,
        },
        {
            "code": "300001",
            "name": "低位C",
            "lbts": 0,
            "amount_wan": 20000,
            "turnover_pct": 9,
            "pct_chg": 7,
            "days_from_low": 2,
            "platform_break": True,
        },
        {
            "code": "002001",
            "name": "链D",
            "lbts": 0,
            "amount_wan": 30000,
            "turnover_pct": 5,
            "pct_chg": 4,
            "relation_type": "SUPPLY_CHAIN",
            "is_chain_core": True,
            "diffusion": True,
        },
        {
            "code": "000002",
            "name": "跟风E",
            "lbts": 1,
            "amount_wan": 5000,
            "turnover_pct": 22,
            "pct_chg": -1,
            "broke": True,
        },
    ]


def test_roles_unique_limitup_leader():
    out = classify_theme_roles(_stocks(), theme_id="THM_T", theme_name="测试")
    leaders = [
        r for r in out["roles"] if r["stock_role"] == ROLE_LIMITUP_LEADER
    ]
    assert len(leaders) == 1
    assert leaders[0]["stock_code"] == "600519"
    # 容量中军可能是主角色或 alt（趋势龙头优先级更高）
    assert any(
        r["stock_role"] == ROLE_CAPACITY_CORE
        or ROLE_CAPACITY_CORE in (r.get("alt_roles") or [])
        for r in out["roles"]
    )


def test_structure_diffusion_tags():
    diff = analyze_structure_diffusion(
        _stocks(), theme_id="THM_T", theme_name="测试", prev_follower_n=0
    )
    assert diff["structure_state"]
    assert "roles" in diff
    assert diff["counts"]["total"] >= 4


def test_four_channels_and_pool():
    stocks = _stocks()
    lim = discover_limitup_candidates(stocks, theme_id="THM_T", theme_name="测试")
    trend = discover_trend_candidates(stocks, theme_id="THM_T", theme_name="测试")
    low = discover_low_position_candidates(
        stocks, theme_id="THM_T", theme_name="测试"
    )
    chain = discover_industry_chain_candidates(
        stocks, theme_id="THM_T", theme_name="测试"
    )
    assert lim
    assert any(c["candidate_channel"] == "LIMITUP" for c in lim)
    assert low
    assert chain
    pool = merge_candidate_pool(lim, trend, low, chain, asof="2026-12-04")
    assert pool["n"] >= 3
    assert sum(pool["by_channel"].values()) == pool["n"]
    for c in pool["candidates"]:
        assert c["candidate_id"].startswith("CAD_")
        assert c["candidate_status"] in (
            "WATCH",
            "RESEARCH",
            "CONDITION_PENDING",
            "CONFIRMED_FOR_REVIEW",
            "INVALIDATED",
            "EXCLUDED",
            "DATA_EXCEPTION",
        )


def test_risk_veto_blocked_theme():
    pool = merge_candidate_pool(
        [
            {
                "stock_code": "600519",
                "theme_id": "THM_X",
                "candidate_channel": "LIMITUP",
                "candidate_status": "CONFIRMED_FOR_REVIEW",
                "confidence": 0.9,
            }
        ],
        asof="2026-12-04",
    )
    out = apply_risk_to_pool(
        pool,
        market={"market_state": "EXPANSION"},
        themes_by_id={
            "THM_X": {"data_quality": {"status": "FAIL"}, "theme_id": "THM_X"}
        },
    )
    assert out["candidates"][0]["candidate_status"] == "EXCLUDED"
    assert out["risk"]["level"] == "BLOCKED"


def test_risk_invalid_code():
    r = assess_candidate_risk(
        {"stock_code": "12", "candidate_channel": "TREND", "candidate_status": "WATCH"}
    )
    assert r["vetoed"] is True
    assert r["candidate"]["candidate_status"] == "DATA_EXCEPTION"
