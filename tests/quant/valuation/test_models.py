"""Behavior tests for valuation profit normalization."""
from __future__ import annotations

from quant.valuation.models import normalize_profit, run_dcf_simple, run_pe_scenarios
from quant.valuation.report import render_markdown


def test_normalize_profit_derives_profit_and_applies_confirmed_adjustments():
    result = normalize_profit(
        {
            "eps": 2.0,
            "shares": 50.0,
            "report_date": "2026-09-30",
            "company_type": "成长制造型",
            "adjustment_ledger": {
                "items": [
                    {
                        "id": "confirmed",
                        "review_status": "CONFIRMED",
                        "report_date": "2026-09-30",
                        "amount_after_tax": 20.0,
                        "direction": "add",
                    },
                    {
                        "id": "draft",
                        "review_status": "DRAFT",
                        "report_date": "2026-09-30",
                        "amount_after_tax": 1_000.0,
                        "direction": "add",
                    },
                ]
            },
        }
    )

    assert result["status"] == "PASS"
    assert result["P1_reported"] == 100.0
    assert result["P1_source"] == "eps_x_shares"
    # P2 缺失不伪装；p2_proxy 承载 P1
    assert result["P2_deducted"] is None
    assert result["p2_proxy"] == 100.0
    assert result["P3_adjusted"] == 120.0
    assert result["P4_normalized"] == 120.0
    assert result["P5_cycle_mid"] is None
    assert [item["id"] for item in result["adjustments_applied"]] == ["confirmed"]
    assert "已应用 1 项审核调整" in result["note"]
    assert "禁止单季度×4" in result["note"]
    assert "成长型以当期 P3 为 P4" in result["note"]
    assert any("DATA_MISSING:P2" in w for w in result["warnings"])


def test_normalize_profit_prefers_np_parent_over_eps():
    """C5-2：有净利润时不用冲突的 EPS×股本覆盖。"""
    result = normalize_profit(
        {
            "np_parent": 500.0,
            "eps": 2.0,
            "shares": 50.0,  # 若用 EPS 会得到 100，不得覆盖 500
            "np_adj": 480.0,
            "company_type": "成长制造型",
        }
    )
    assert result["P1_reported"] == 500.0
    assert result["P1_source"] == "np_parent"
    assert result["P2_deducted"] == 480.0
    assert result["p2_proxy"] is None


def test_normalize_profit_keeps_real_p2_and_null_p5_for_stable():
    result = normalize_profit(
        {
            "np_parent": -100.0,
            "np_adj": -100.0,
            "company_type": "稳定成熟型",
            "cycle_mid_profit": 200.0,
            "annual_history": [{"np_adj": 100.0}] * 3,
        }
    )

    assert result["P2_deducted"] == -100.0
    assert result["p2_proxy"] is None
    assert result["P3_adjusted"] == -100.0
    assert result["P4_normalized"] == 200.0
    assert result["P5_cycle_mid"] is None
    assert "稳定型 P4 取近 3 年年报中枢" in result["note"]
    assert any("当期 P3≤0" in warning for warning in result["warnings"])

    # C5-4：报告不展示无意义 P5 行
    md = render_markdown(
        {
            "symbol": "1",
            "company": {},
            "company_type": {"primary": "稳定成熟型"},
            "inputs": {},
            "data_quality": {"status": "PASS", "warnings": []},
            "market_state": {},
            "versions": {},
            "profit": result,
            "forecast": {},
            "valuations": {"PE": {"status": "N/A"}, "CYCLE_PE": {"status": "N/A"}},
            "reverse": {},
            "risks": [],
        }
    )
    assert "P5 周期中枢" not in md


def test_normalize_profit_exposes_p5_only_for_cyclical():
    result = normalize_profit(
        {
            "np_parent": 50.0,
            "np_adj": 40.0,
            "company_type": "强周期型",
            "cycle_mid_profit": 80.0,
            "annual_history": [{"np_adj": 80.0}] * 3,
        }
    )
    assert result["P5_cycle_mid"] == 80.0
    assert result["P4_normalized"] == 80.0


def test_run_dcf_simple_is_profit_cap_proxy():
    out = run_dcf_simple({"P4_normalized": 1e8}, {"wacc": 0.09, "g": 0.03, "years": 5})
    assert out["status"] == "PROXY"
    assert out["model_code"] == "PROFIT_CAP_PROXY"
    assert out["applicability"] == "C"
    assert out["equity_value"] > 0


def test_pe_uncalibrated_requires_review():
    """C9-2：未校准 PE → REVIEW_REQUIRED，情景仍可算。"""
    pe = run_pe_scenarios(
        {"P4_normalized": 1e8},
        "稳定成熟型",
        {
            "stable_base": 18,
            "bear_mult": 0.75,
            "bull_mult": 1.25,
            "calibration_status": "uncalibrated",
        },
    )
    assert pe["status"] == "PASS"
    assert pe["calibration_status"] == "uncalibrated"
    assert pe["review_required"] is True
    assert pe["review_flag"] == "REVIEW_REQUIRED"
    assert pe["applicability"] == "B"
    assert pe["scenarios"]["base"]["equity_value"] > 0

    md = render_markdown(
        {
            "symbol": "600519",
            "company": {"name": "t"},
            "company_type": {"primary": "稳定成熟型"},
            "inputs": {"pit_status": "PIT_OK"},
            "data_quality": {"status": "PASS", "warnings": []},
            "market_state": {},
            "versions": {},
            "profit": {"P4_normalized": 1e8},
            "forecast": {},
            "valuations": {
                "PE": pe,
                "CYCLE_PE": {"status": "N/A"},
                "PB": {"status": "N/A"},
                "DIVIDEND_YIELD": {"status": "N/A"},
                "DCF": {"status": "PROXY", "model_code": "PROFIT_CAP_PROXY"},
            },
            "reverse": {},
            "risks": [],
        }
    )
    assert "REVIEW_REQUIRED" in md
    assert "uncalibrated" in md
