"""Operational acceptance checks for completed theme-close reports."""
from __future__ import annotations

import json

from scripts import theme_close_acceptance as acceptance


def _report(
    trade_date: str,
    *,
    include_pair: bool,
    snapshot_id: str = "tdx-shared",
) -> dict:
    pair_date = "2026-11-23" if trade_date == "2026-11-24" else None
    daily = []
    audit_rows = []
    if include_pair and pair_date:
        daily.append({
            "trade_date": pair_date,
            "next_date": trade_date,
        })
        audit_rows.append({
            "trade_date": pair_date,
            "next_date": trade_date,
            "matched_items": 80,
            "radar_snapshot_id": snapshot_id,
            "stockdb_snapshot_id": snapshot_id,
            "membership_snapshot_id": snapshot_id,
        })
    elif pair_date:
        audit_rows.append({
            "trade_date": pair_date,
            "expected_next_date": trade_date,
            "skip_reason": "missing_next_day_em_label",
        })

    next_dates = {
        "2026-11-23": "2026-11-24",
        "2026-11-24": "2026-11-25",
    }
    audit_rows.append({
        "trade_date": trade_date,
        "expected_next_date": next_dates[trade_date],
        "skip_reason": "missing_next_day_em_label",
    })
    paired_days = len(daily)
    return {
        "membership_mode": "point_in_time",
        "membership_condition": "point_in_time_snapshot",
        "production_integration_allowed": False,
        "ranking_integration": "disabled",
        "data_audit": {
            "paired_days": paired_days,
            "daily_audit": audit_rows,
        },
        "evaluation": {
            "method": {
                "weight": 2.0,
                "top_n": 3,
                "one_way_cost_bps": 10.0,
            },
            "summary": {"evaluated_days": paired_days},
            "daily": daily,
            "diagnostics": {
                "significance": {},
                "stability": {},
                "cost": {},
            },
            "gate": {
                "pass": False,
                "reason": "requires_at_least_20_paired_days",
            },
        },
    }


def _quality(trade_date: str, *, gate_passed: bool = True) -> dict:
    return {
        "trade_date": trade_date,
        "membership_condition": "point_in_time_snapshot",
        "metrics": {"gate_passed": gate_passed},
        "ranking_integration": "disabled",
    }


def _hotspot(trade_date: str) -> dict:
    return {
        "trade_date": trade_date,
        "status": "ok",
        "view": "tdx_full_membership_evidence",
        "concepts": [{
            "rank": 1,
            "limit_up_count": 1,
            "limit_up_members": [{"code": "000001", "lbts": 2}],
            "member_count": 2,
            "covered_members": 2,
            "missing_members": 0,
            "main_force_inflow": 150.0,
            "retail_inflow": -50.0,
            "main_retail_diff": 200.0,
        }],
        "concept_count": 1,
        "data_sources": {
            "membership_snapshot_id": "tdx-shared",
            "flow_contract_version": "main_xl_l_retail_m_s.v1",
        },
        "research_only": True,
        "ranking_integration": "disabled",
    }


def _aggregate(trade_date: str) -> dict:
    return {
        "trade_date": trade_date,
        "meta": {
            "trade_date": trade_date,
            "concept_count": 1,
            "stock_rows": 1,
            "membership_mode": "point_in_time",
            "membership_snapshot": {"snapshot_id": "tdx-shared"},
        },
        "membership_condition": "point_in_time_snapshot",
        "ranking_integration": "disabled",
        "items": [{
            "trade_date": trade_date,
            "membership_snapshot_id": "tdx-shared",
            "super_inflow": 200.0,
            "big_inflow": -50.0,
            "mid_inflow": -20.0,
            "small_inflow": -30.0,
            "net_inflow": 150.0,
            "main_force_inflow": 150.0,
            "retail_inflow": -50.0,
            "large_force_inflow": 150.0,
            "main_force_diff": 0.0,
        }],
    }


def _moneyflow(trade_date: str) -> dict:
    return {
        "trade_date": trade_date,
        "source": "stockdb_moneyflow",
        "unit": "CNY",
        "items": [_aggregate(trade_date)["items"][0]],
    }


def _audit(report: dict, quality: dict, **kwargs) -> dict:
    trade_date = kwargs["trade_date"]
    return acceptance.audit_close(
        report,
        quality,
        kwargs.pop("hotspot", None) or _hotspot(trade_date),
        kwargs.pop("aggregate", None) or _aggregate(trade_date),
        kwargs.pop("moneyflow", None) or _moneyflow(trade_date),
        **kwargs,
    )


def test_missing_shadow_report_is_pending(tmp_path, capsys) -> None:
    exit_code = acceptance.main([
        "--date", "20261124",
        "--shadow-root", str(tmp_path / "shadow"),
        "--fund-dir", str(tmp_path / "full"),
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert result["status"] == "pending"
    assert result["reason"] == "shadow_report_not_found"


def test_unmatured_current_label_is_a_valid_waiting_state() -> None:
    result = _audit(
        _report("2026-11-23", include_pair=False),
        _quality("2026-11-23"),
        trade_date="2026-11-23",
    )

    assert result["status"] == "passed"
    assert result["paired_days"] == 0
    assert result["waiting_for_next_label"] == {
        "trade_date": "2026-11-23",
        "expected_next_date": "2026-11-24",
    }
    assert result["research_gate_pass"] is False


def test_first_matured_pair_is_reported_without_passing_research_gate() -> None:
    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        trade_date="2026-11-24",
        previous_report=_report("2026-11-23", include_pair=False),
    )

    assert result["status"] == "passed"
    assert result["new_pair_dates"] == ["2026-11-23"]
    assert result["first_pair_formed"] is True
    assert result["paired_days"] == 1
    assert result["research_gate_pass"] is False


def test_offline_recovery_is_explicitly_labelled() -> None:
    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        trade_date="2026-11-24",
        previous_report=_report("2026-11-23", include_pair=False),
        execution_mode="recovered_offline",
    )

    assert result["status"] == "passed"
    assert result["execution_mode"] == "recovered_offline"
    assert result["research_gate_pass"] is False


def test_matured_previous_day_cannot_disappear_from_new_report() -> None:
    result = _audit(
        _report("2026-11-24", include_pair=False),
        _quality("2026-11-24"),
        trade_date="2026-11-24",
        previous_report=_report("2026-11-23", include_pair=False),
    )

    assert result["status"] == "failed"
    assert "matured_previous_day_not_paired" in result["failures"]


def test_paired_day_rejects_mismatched_membership_snapshots() -> None:
    report = _report("2026-11-24", include_pair=True)
    report["data_audit"]["daily_audit"][0]["radar_snapshot_id"] = "tdx-other"

    result = _audit(
        report,
        _quality("2026-11-24"),
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "paired_day_snapshot_mismatch" in result["failures"]


def test_same_day_quality_gate_is_required() -> None:
    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24", gate_passed=False),
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_quality_gate_failed" in result["failures"]


def test_operational_acceptance_never_allows_production_integration() -> None:
    report = _report("2026-11-24", include_pair=True)
    report["production_integration_allowed"] = True

    result = _audit(
        report,
        _quality("2026-11-24"),
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "production_integration_not_disabled" in result["failures"]
    assert result["production_integration_allowed"] is False


def test_legacy_report_is_stale_instead_of_misreporting_changed_weight() -> None:
    report = _report("2026-11-23", include_pair=False)
    del report["evaluation"]["method"]["one_way_cost_bps"]
    del report["evaluation"]["diagnostics"]

    result = _audit(
        report,
        _quality("2026-11-23"),
        trade_date="2026-11-23",
    )

    assert result["status"] == "failed"
    assert result["failures"] == ["missing_p1_diagnostics"]


def test_degraded_hotspot_evidence_fails_operational_acceptance() -> None:
    hotspot = _hotspot("2026-11-24")
    hotspot["status"] = "degraded"

    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        hotspot=hotspot,
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_hotspot_not_ok" in result["failures"]


def test_hotspot_and_aggregate_must_share_the_same_snapshot() -> None:
    aggregate = _aggregate("2026-11-24")
    aggregate["meta"]["membership_snapshot"]["snapshot_id"] = "tdx-other"

    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        aggregate=aggregate,
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_hotspot_snapshot_mismatch" in result["failures"]


def test_hotspot_card_must_preserve_main_retail_reconciliation() -> None:
    hotspot = _hotspot("2026-11-24")
    hotspot["concepts"][0]["main_retail_diff"] = 199.0

    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        hotspot=hotspot,
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_hotspot_cards_invalid" in result["failures"]


def test_stock_flow_must_match_all_four_order_buckets() -> None:
    moneyflow = _moneyflow("2026-11-24")
    moneyflow["items"][0]["main_force_inflow"] = 151.0

    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        moneyflow=moneyflow,
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_stock_flow_contract_mismatch" in result["failures"]

    for field in (
        "super_inflow",
        "big_inflow",
        "mid_inflow",
        "small_inflow",
        "net_inflow",
        "main_force_inflow",
        "retail_inflow",
        "large_force_inflow",
        "main_force_diff",
    ):
        moneyflow["items"][0][field] = None
    empty_result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        moneyflow=moneyflow,
        trade_date="2026-11-24",
    )
    assert empty_result["status"] == "failed"
    assert "same_day_stock_flow_contract_mismatch" in empty_result["failures"]


def test_aggregate_flow_must_match_all_four_order_buckets() -> None:
    aggregate = _aggregate("2026-11-24")
    aggregate["items"][0]["retail_inflow"] = -49.0

    result = _audit(
        _report("2026-11-24", include_pair=True),
        _quality("2026-11-24"),
        aggregate=aggregate,
        trade_date="2026-11-24",
    )

    assert result["status"] == "failed"
    assert "same_day_aggregate_flow_contract_mismatch" in result["failures"]


def test_missing_hotspot_evidence_is_not_accepted(tmp_path, capsys) -> None:
    shadow_dir = tmp_path / "shadow" / "through_20261124"
    shadow_dir.mkdir(parents=True)
    (shadow_dir / "stockdb_theme_shadow_report.json").write_text(
        json.dumps(_report("2026-11-24", include_pair=True)),
        encoding="utf-8",
    )
    fund_dir = tmp_path / "full"
    fund_dir.mkdir()
    (fund_dir / "stockdb_em_reconcile_20261124.json").write_text(
        json.dumps(_quality("2026-11-24")),
        encoding="utf-8",
    )

    exit_code = acceptance.main([
        "--date", "20261124",
        "--shadow-root", str(tmp_path / "shadow"),
        "--fund-dir", str(fund_dir),
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert result["status"] == "failed"
    assert "stockdb_hotspot_evidence_20261124.json" in result["error"]


def test_default_artifacts_are_resolved_from_repo_not_cwd(
    tmp_path, monkeypatch, capsys
) -> None:
    repo = tmp_path / "repo"
    shadow_dir = repo / "outputs" / "theme_fund" / "shadow_pit" / "through_20261124"
    fund_dir = repo / "outputs" / "theme_fund" / "full"
    shadow_dir.mkdir(parents=True)
    fund_dir.mkdir(parents=True)
    payloads = {
        shadow_dir / "stockdb_theme_shadow_report.json": _report(
            "2026-11-24", include_pair=True
        ),
        fund_dir / "stockdb_em_reconcile_20261124.json": _quality("2026-11-24"),
        fund_dir / "stockdb_hotspot_evidence_20261124.json": _hotspot("2026-11-24"),
        fund_dir / "stockdb_tdx_concept_20261124.json": _aggregate("2026-11-24"),
        fund_dir / "stockdb_moneyflow_20261124.json": _moneyflow("2026-11-24"),
    }
    for path, payload in payloads.items():
        path.write_text(json.dumps(payload), encoding="utf-8")
    caller_cwd = tmp_path / "outside"
    caller_cwd.mkdir()
    monkeypatch.setattr(acceptance, "_REPO", repo)
    monkeypatch.chdir(caller_cwd)

    exit_code = acceptance.main(["--date", "20261124"])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["status"] == "passed"
    assert result["artifacts"]["shadow_report"] == str(
        shadow_dir / "stockdb_theme_shadow_report.json"
    )
