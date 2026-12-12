"""C13-3：流程 Step 检查清单。"""
from __future__ import annotations

from quant.valuation.process import build_process_checklist
from quant.valuation.report import render_markdown


def _sample(**kw):
    base = {
        "symbol": "600000",
        "valuation_date": "2026-12-01",
        "data_cutoff_date": "2026-11-30",
        "compute_status": "SUCCESS",
        "inputs": {"pit_status": "PIT_OK", "source": "test", "shares": 1e8},
        "data_quality": {"status": "PASS", "warnings": []},
        "profit": {"P4_normalized": 1e8, "P2_deducted": 9e7, "status": "PASS"},
        "financial_quality": {"signals": []},
        "company_type": {
            "primary": "stable",
            "confidence": 0.5,
            "dimensions": {"industry_attr": "稳定消费制造", "operating_stage": "成熟期"},
            "applicable_models": ["PE"],
            "inapplicable_models": ["CYCLE_PE"],
        },
        "forecast": {"scenarios": {"base": {"np": 1e8}, "bear": {}, "bull": {}}},
        "valuations": {"PE": {"status": "PASS", "model_code": "PE", "equity_value": 1e9}},
        "cross_validation": {
            "policy": "NO_SIMPLE_AVERAGE",
            "primary": {"status": "PASS", "model_code": "PE", "equity_value": 1e9},
            "cross_checks": [],
        },
        "reverse": {"implied_profit": 1e8},
        "market_state": {
            "liquidity": {"liquidity_band": "normal", "affects_fundamental_value": False}
        },
        "risks": [],
        "hard_stops": [],
        "consistency_checks": {"status": "PASS", "findings": []},
        "review_checklist": {
            "checklist_pass": True,
            "formal_conclusion_allowed": True,
            "blocking_failures": [],
        },
        "versions": {"parameter_hash": "abc", "snapshot_readonly": True},
        "run_id": "val_proc_test",
        "report_markdown": "# ok",
        "immutable": True,
    }
    base.update(kw)
    return base


def test_process_checklist_has_17_steps():
    pc = build_process_checklist(_sample(), saved=True)
    assert pc["schema"] == "C13-3"
    assert len(pc["steps"]) == 17
    assert pc["summary"]["fail"] == 0
    assert pc["summary"]["pass"] >= 14


def test_missing_report_marks_step17_skip():
    raw = _sample()
    del raw["report_markdown"]
    pc = build_process_checklist(raw, saved=False)
    s17 = next(s for s in pc["steps"] if s["step"] == 17)
    assert s17["status"] == "SKIP"


def test_report_mentions_process_checklist():
    result = _sample()
    result["process_checklist"] = build_process_checklist(result, saved=True)
    md = render_markdown(result)
    assert "流程清单（C13-3）" in md
