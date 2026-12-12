"""C20 SOP / 审核清单 + C16-3 回测资格。"""
from __future__ import annotations

from quant.valuation.report import render_markdown
import pytest

from quant.valuation.sop import (
    attach_sop,
    build_review_checklist,
    can_set_approved,
    set_review_approved,
)


def _base_result(**overrides):
    base = {
        "compute_status": "SUCCESS",
        "status": "SUCCESS",
        "review_status": "DRAFT",
        "inputs": {
            "pit_status": "PIT_OK",
            "shares": 1e8,
            "shares_basis": "total",
            "float_shares": 8e7,
        },
        "profit": {
            "P1_reported": 1e8,
            "P2_deducted": 9e7,
            "P4_normalized": 1e8,
        },
        "company_type": {
            "primary": "stable",
            "applicable_models": ["PE", "PB"],
        },
        "valuations": {
            "PE": {"status": "PASS", "model_code": "PE"},
            "DCF": {
                "status": "PROXY",
                "model_code": "PROFIT_CAP_PROXY",
                "applicability": "C",
            },
        },
        "hard_stops": [],
    }
    base.update(overrides)
    return base


def test_checklist_pass_when_pit_p1_p2_shares_and_formal_model():
    cl = build_review_checklist(_base_result())
    assert cl["formal_conclusion_allowed"] is True
    assert cl["checklist_pass"] is True
    assert "PIT" not in cl["blocking_failures"]


def test_pit_incomplete_blocks_formal_and_excludes_strict_backtest():
    raw = _base_result(inputs={"pit_status": "PIT_INCOMPLETE", "shares": 1e8})
    out = attach_sop(raw)
    assert out["review_checklist"]["formal_conclusion_allowed"] is False
    assert out["backtest_eligibility"] == "EXCLUDED_PIT_INCOMPLETE"
    assert out["review_status"] == "DRAFT"
    ok, reason = can_set_approved(out, actor_role="reviewer")
    assert ok is False
    assert "PIT" in reason


def test_missing_p2_is_warn_not_fake_pass():
    cl = build_review_checklist(
        _base_result(
            profit={
                "P1_reported": 1e8,
                "P2_deducted": None,
                "p2_proxy": 1e8,
                "P4_normalized": 1e8,
            }
        )
    )
    p2 = next(i for i in cl["items"] if i["id"] == "P2")
    assert p2["status"] == "WARN"
    assert "不得冒充" in p2["detail"]


def test_researcher_cannot_approve_even_when_formal_ok():
    out = attach_sop(_base_result())
    ok, reason = can_set_approved(out, actor_role="researcher")
    assert ok is False
    assert "审核员" in reason


def test_report_includes_checklist_section():
    out = attach_sop(_base_result())
    md = render_markdown(out)
    assert "## 10. 审核清单（C20）" in md
    assert "正式结论允许" in md
    assert "回测资格" in md


def test_set_review_approved_requires_reviewer_and_formal_ok():
    out = attach_sop(_base_result())
    with pytest.raises(PermissionError):
        set_review_approved(out, actor="r1", actor_role="researcher")
    approved = set_review_approved(out, actor="rev_a", actor_role="reviewer")
    assert approved["review_status"] == "APPROVED"
    assert approved["approved_by"] == "rev_a"
    assert approved["approval"]["status"] == "APPROVED"


def test_set_review_approved_blocked_when_pit_incomplete():
    raw = attach_sop(
        _base_result(inputs={"pit_status": "PIT_INCOMPLETE", "shares": 1e8})
    )
    with pytest.raises(PermissionError, match="PIT"):
        set_review_approved(raw, actor="rev_a", actor_role="admin")
