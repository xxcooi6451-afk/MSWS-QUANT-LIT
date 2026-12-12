"""Stage C：PE×利润敏感性。"""
from __future__ import annotations

from quant.valuation.report import render_markdown
from quant.valuation.sensitivity import build_pe_sensitivity


def test_pe_sensitivity_grid_center_equals_base():
    sens = build_pe_sensitivity(
        {
            "PE": {
                "status": "PASS",
                "scenarios": {"base": {"pe": 10.0, "profit": 1e8}},
            }
        },
        {"P4_normalized": 1e8},
    )
    assert sens["status"] == "PASS"
    assert sens["base_equity"] == 1e9
    # center cell profit0 × pe0
    mid_row = sens["grid"][2]
    assert mid_row["values"][2] == 1e9
    assert abs(sens["grid"][0]["values"][0] - (10 * 0.8) * (1e8 * 0.8)) < 1e-3


def test_sensitivity_na_without_pe():
    sens = build_pe_sensitivity({"PE": {"status": "N/A"}}, {"P4_normalized": 1e8})
    assert sens["status"] == "N/A"


def test_report_includes_sensitivity_section():
    sens = build_pe_sensitivity(
        {"PE": {"status": "PASS", "scenarios": {"base": {"pe": 12.0, "profit": 2e8}}}},
        {},
    )
    md = render_markdown(
        {
            "symbol": "600000",
            "company": {"symbol": "600000"},
            "inputs": {"pit_status": "PIT_OK"},
            "profit": {"P4_normalized": 2e8},
            "versions": {},
            "valuations": {"PE": {"status": "PASS", "scenarios": {}}},
            "sensitivity": sens,
            "reverse": {},
            "risks": [],
            "run_id": "val_sens",
        }
    )
    assert "## 7.1 敏感性（PE × 利润）" in md
    assert "禁止与其他模型平均" in md
