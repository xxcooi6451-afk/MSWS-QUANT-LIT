"""C9-5：主模型 + 交叉验证，禁止简单平均。"""
from __future__ import annotations

from quant.valuation.cross_validate import build_cross_validation, select_primary_model
from quant.valuation.report import render_markdown


def test_selects_pe_as_primary_not_average():
    vals = {
        "PE": {"status": "PASS", "model_code": "PE", "equity_value": 2e9},
        "PB": {"status": "PASS", "model_code": "PB", "equity_value": 1e9},
        "DCF": {
            "status": "PROXY",
            "model_code": "PROFIT_CAP_PROXY",
            "equity_value": 3e9,
            "applicability": "C",
        },
    }
    cv = build_cross_validation(vals, {"applicable_models": ["PE", "PB"]})
    assert cv["no_simple_average"] is True
    assert cv["blended_equity_value"] is None
    assert cv["primary"]["model_code"] == "PE"
    assert cv["primary"]["equity_value"] == 2e9
    pb = next(c for c in cv["cross_checks"] if c["key"] == "PB")
    assert "相对主模型" in (pb.get("diff_vs_primary") or "")
    proxy = next(c for c in cv["cross_checks"] if c["key"] == "DCF")
    assert proxy["role"] == "proxy_cross"


def test_proxy_cannot_become_primary():
    vals = {
        "DCF": {
            "status": "PROXY",
            "model_code": "PROFIT_CAP_PROXY",
            "equity_value": 5e9,
        },
        "PE": {"status": "N/A", "reason": "亏损"},
    }
    primary = select_primary_model(vals)
    assert primary["status"] == "N/A"
    assert primary.get("equity_value") is None


def test_uncalibrated_pe_cannot_be_primary():
    """C9-2/C9-5：未校准 PE 不得升格为主模型，应回落到 PB。"""
    vals = {
        "PE": {
            "status": "PASS",
            "model_code": "PE",
            "equity_value": 3e9,
            "calibration_status": "uncalibrated",
            "review_required": True,
            "review_flag": "REVIEW_REQUIRED",
            "applicability": "B",
        },
        "PB": {"status": "PASS", "model_code": "PB", "equity_value": 1.2e9},
    }
    primary = select_primary_model(vals)
    assert primary["status"] == "PASS"
    assert primary["model_code"] == "PB"
    assert primary["equity_value"] == 1.2e9
    cv = build_cross_validation(vals)
    pe_cross = next(c for c in cv["cross_checks"] if c["key"] == "PE")
    assert pe_cross["status"] == "PASS"
    assert "相对主模型" in (pe_cross.get("diff_vs_primary") or "")


def test_report_shows_no_simple_average_policy():
    md = render_markdown(
        {
            "symbol": "000001",
            "company": {"symbol": "000001", "name": "测"},
            "inputs": {"pit_status": "PIT_OK", "shares_basis": "total"},
            "profit": {"P4_normalized": 1e8},
            "versions": {},
            "valuations": {
                "PE": {"status": "PASS", "model_code": "PE", "equity_value": 2e9, "scenarios": {}},
                "PB": {"status": "PASS", "model_code": "PB", "equity_value": 1.5e9},
                "DCF": {"status": "PROXY", "model_code": "PROFIT_CAP_PROXY", "equity_value": 1e9},
            },
            "cross_validation": build_cross_validation(
                {
                    "PE": {"status": "PASS", "model_code": "PE", "equity_value": 2e9},
                    "PB": {"status": "PASS", "model_code": "PB", "equity_value": 1.5e9},
                    "DCF": {
                        "status": "PROXY",
                        "model_code": "PROFIT_CAP_PROXY",
                        "equity_value": 1e9,
                    },
                }
            ),
            "reverse": {},
            "risks": [],
            "hard_stops": [],
            "run_id": "val_cv",
        }
    )
    assert "禁止简单平均" in md or "NO_SIMPLE_AVERAGE" in md
    assert "主模型" in md
    assert "差异解释" in md
