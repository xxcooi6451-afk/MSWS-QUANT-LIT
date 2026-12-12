"""C19-1：参数变更版本/审批/生效日/diff。"""
from __future__ import annotations

import pytest

from quant.valuation import param_audit as pa


def test_diff_parameters_lists_changed_paths():
    d = pa.diff_parameters(
        {"valuation": {"pe": {"stable_base": 18.0}}},
        {"valuation": {"pe": {"stable_base": 20.0, "growth_base": 28.0}}},
    )
    paths = {x["path"] for x in d}
    assert "valuation.pe.stable_base" in paths
    assert "valuation.pe.growth_base" in paths


def test_propose_approve_promote_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    before = {"valuation": {"pe": {"stable_base": 18.0}}}
    after = {"valuation": {"pe": {"stable_base": 19.0}}}
    rec = pa.propose_parameter_change(
        parameter_version="2026.12.1",
        before=before,
        after=after,
        author="researcher_a",
        effective_date="2020-01-01",
        note="raise stable pe",
    )
    assert rec["status"] == "PENDING"
    assert rec["diff"]
    ok, reason = pa.can_promote_to_production(rec["change_id"])
    assert ok is False
    assert "未审批" in reason

    with pytest.raises(PermissionError):
        pa.approve_parameter_change(
            rec["change_id"], approver="r1", role="researcher"
        )

    approved = pa.approve_parameter_change(
        rec["change_id"], approver="reviewer_b", role="reviewer"
    )
    assert approved["status"] == "APPROVED"
    assert approved["approver"] == "reviewer_b"

    ok, _ = pa.can_promote_to_production(rec["change_id"])
    assert ok is True
    promoted = pa.mark_promoted(rec["change_id"])
    assert promoted["status"] == "PROMOTED"
    assert promoted["promoted"] is True


def test_future_effective_date_blocks_promote(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    rec = pa.propose_parameter_change(
        parameter_version="t",
        before={},
        after={"x": 1},
        author="a",
        effective_date="2099-01-01",
    )
    pa.approve_parameter_change(rec["change_id"], approver="r", role="admin")
    ok, reason = pa.can_promote_to_production(rec["change_id"])
    assert ok is False
    assert "生效日" in reason


def test_attach_valuation_diff(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    rec = pa.propose_parameter_change(
        parameter_version="t",
        before={"a": 1},
        after={"a": 2},
        author="a",
        effective_date="2020-01-01",
    )
    out = pa.attach_valuation_diff(
        rec["change_id"],
        before_run={
            "run_id": "val_1",
            "symbol": "600000",
            "cross_validation": {
                "primary": {"model_code": "PE", "equity_value": 1e9}
            },
        },
        after_run={
            "run_id": "val_2",
            "symbol": "600000",
            "cross_validation": {
                "primary": {"model_code": "PE", "equity_value": 1.1e9}
            },
        },
    )
    assert out["valuation_diff"]["equity_delta"] == pytest.approx(1e8)


def test_list_changes_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    rec = pa.propose_parameter_change(
        parameter_version="2026.12.1",
        before={"x": 1},
        after={"x": 2},
        author="a",
        effective_date="2020-01-01",
    )
    items = pa.list_changes(limit=10)
    assert items
    assert items[0]["change_id"] == rec["change_id"]
    assert items[0]["status"] == "PENDING"
    assert items[0]["diff_n"] == 1


def test_promote_requires_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path))
    rec = pa.propose_parameter_change(
        parameter_version="t",
        before={},
        after={"y": 1},
        author="a",
        effective_date="2020-01-01",
    )
    ok, _ = pa.can_promote_to_production(rec["change_id"])
    assert ok is False
    pa.approve_parameter_change(rec["change_id"], approver="r", role="admin")
    ok, _ = pa.can_promote_to_production(rec["change_id"])
    assert ok is True
    promoted = pa.mark_promoted(rec["change_id"])
    assert promoted["status"] == "PROMOTED"
