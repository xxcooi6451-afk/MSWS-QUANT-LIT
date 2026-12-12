"""Read-only operational acceptance for a completed theme-close report.

Exit codes: 0 = artifacts passed, 1 = invalid/inconsistent artifacts,
2 = the requested shadow report does not exist yet. Research-gate failure is
reported separately and never enables production integration.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.sector.fund_flow import FLOW_CONTRACT_VERSION  # noqa: E402
from quant.store.trade_calendar import DEFAULT_CN_CALENDAR  # noqa: E402


def _fail(failures: list[str], reason: str) -> None:
    if reason not in failures:
        failures.append(reason)


def _flow_identity_valid(row: dict[str, Any], *, allow_empty: bool = False) -> bool:
    fields = (
        "super_inflow",
        "big_inflow",
        "mid_inflow",
        "small_inflow",
        "net_inflow",
        "main_force_inflow",
        "retail_inflow",
        "large_force_inflow",
        "main_force_diff",
    )
    if all(row.get(field) is None for field in fields):
        return allow_empty
    try:
        main = float(row["main_force_inflow"])
        retail = float(row["retail_inflow"])
        net = float(row["net_inflow"])
        return all((
            math.isclose(
                main,
                float(row["super_inflow"]) + float(row["big_inflow"]),
                rel_tol=1e-12,
                abs_tol=0.01,
            ),
            math.isclose(
                retail,
                float(row["mid_inflow"]) + float(row["small_inflow"]),
                rel_tol=1e-12,
                abs_tol=0.01,
            ),
            math.isclose(
                float(row["large_force_inflow"]),
                main,
                rel_tol=1e-12,
                abs_tol=0.01,
            ),
            math.isclose(
                float(row["main_force_diff"]),
                net - main,
                rel_tol=1e-12,
                abs_tol=0.01,
            ),
        ))
    except (KeyError, TypeError, ValueError):
        return False


def _audit_hotspot(
    failures: list[str],
    hotspot: dict[str, Any],
    aggregate: dict[str, Any],
    moneyflow: dict[str, Any],
    *,
    trade_date: str,
) -> dict[str, Any]:
    sources = dict(hotspot.get("data_sources") or {})
    meta = dict(aggregate.get("meta") or {})
    snapshot = sources.get("membership_snapshot_id")
    concepts = hotspot.get("concepts")
    if not isinstance(concepts, list):
        concepts = []
        _fail(failures, "same_day_hotspot_cards_invalid")
    if not concepts and hotspot.get("concept_count"):
        _fail(failures, "same_day_hotspot_cards_invalid")

    if hotspot.get("trade_date") != trade_date:
        _fail(failures, "same_day_hotspot_date_mismatch")
    if hotspot.get("status") != "ok":
        _fail(failures, "same_day_hotspot_not_ok")
    if hotspot.get("view") != "tdx_full_membership_evidence":
        _fail(failures, "same_day_hotspot_view_invalid")
    if (
        hotspot.get("research_only") is not True
        or hotspot.get("ranking_integration") != "disabled"
        or aggregate.get("ranking_integration") != "disabled"
    ):
        _fail(failures, "production_integration_not_disabled")
    if sources.get("flow_contract_version") != FLOW_CONTRACT_VERSION:
        _fail(failures, "same_day_hotspot_flow_contract_mismatch")
    if (
        aggregate.get("trade_date") != trade_date
        or meta.get("trade_date") != trade_date
        or aggregate.get("membership_condition") != "point_in_time_snapshot"
        or meta.get("membership_mode") != "point_in_time"
    ):
        _fail(failures, "same_day_aggregate_not_point_in_time")
    if hotspot.get("concept_count") != meta.get("concept_count"):
        _fail(failures, "same_day_hotspot_concept_count_mismatch")
    aggregate_snapshot = (meta.get("membership_snapshot") or {}).get("snapshot_id")
    if not snapshot or snapshot != aggregate_snapshot:
        _fail(failures, "same_day_hotspot_snapshot_mismatch")

    stock_items = moneyflow.get("items")
    aggregate_items = aggregate.get("items")
    if not isinstance(stock_items, list) or not isinstance(aggregate_items, list):
        _fail(failures, "same_day_flow_rows_invalid")
        stock_items = stock_items if isinstance(stock_items, list) else []
        aggregate_items = aggregate_items if isinstance(aggregate_items, list) else []
    if (
        moneyflow.get("trade_date") != trade_date
        or moneyflow.get("source") != "stockdb_moneyflow"
        or moneyflow.get("unit") != "CNY"
        or len(stock_items) != meta.get("stock_rows")
        or len(aggregate_items) != meta.get("concept_count")
    ):
        _fail(failures, "same_day_flow_rows_invalid")
    if any(
        not isinstance(row, dict)
        or row.get("trade_date") != trade_date
        or not _flow_identity_valid(row)
        for row in stock_items
    ):
        _fail(failures, "same_day_stock_flow_contract_mismatch")
    if any(
        not isinstance(row, dict)
        or row.get("trade_date") != trade_date
        or row.get("membership_snapshot_id") != aggregate_snapshot
        or not _flow_identity_valid(row, allow_empty=True)
        for row in aggregate_items
    ):
        _fail(failures, "same_day_aggregate_flow_contract_mismatch")

    for expected_rank, card in enumerate(concepts, 1):
        if not isinstance(card, dict):
            _fail(failures, "same_day_hotspot_cards_invalid")
            break
        members = card.get("limit_up_members")
        members_valid = isinstance(members, list)
        if not members_valid:
            members = []
        valid = (
            members_valid
            and card.get("rank") == expected_rank
            and card.get("limit_up_count") == len(members)
            and card.get("covered_members") is not None
            and card.get("missing_members") is not None
            and card.get("member_count")
            == card.get("covered_members") + card.get("missing_members")
        )
        main = card.get("main_force_inflow")
        retail = card.get("retail_inflow")
        difference = card.get("main_retail_diff")
        try:
            difference_valid = (
                difference is None
                if main is None or retail is None
                else math.isclose(
                    float(difference),
                    float(main) - float(retail),
                    rel_tol=1e-12,
                    abs_tol=0.01,
                )
            )
        except (TypeError, ValueError):
            difference_valid = False
        if not valid or not difference_valid:
            _fail(failures, "same_day_hotspot_cards_invalid")

    return {
        "hotspot_status": hotspot.get("status"),
        "hotspot_concept_count": hotspot.get("concept_count"),
        "hotspot_snapshot_id": snapshot,
        "stock_flow_rows_checked": len(stock_items),
        "aggregate_flow_rows_checked": len(aggregate_items),
    }


def audit_close(
    report: dict[str, Any],
    reconcile: dict[str, Any],
    hotspot: dict[str, Any],
    aggregate: dict[str, Any],
    moneyflow: dict[str, Any],
    *,
    trade_date: str,
    previous_report: dict[str, Any] | None = None,
    execution_mode: str = "scheduled",
) -> dict[str, Any]:
    """Validate PIT evidence without treating alpha acceptance as operations."""
    failures: list[str] = []
    evaluation = dict(report.get("evaluation") or {})
    data_audit = dict(report.get("data_audit") or {})
    method = dict(evaluation.get("method") or {})
    summary = dict(evaluation.get("summary") or {})
    daily = list(evaluation.get("daily") or [])
    audit_rows = list(data_audit.get("daily_audit") or [])
    audit_by_date = {
        str(row.get("trade_date")): row
        for row in audit_rows
        if row.get("trade_date")
    }

    if report.get("membership_mode") != "point_in_time":
        _fail(failures, "shadow_membership_not_point_in_time")
    if report.get("membership_condition") != "point_in_time_snapshot":
        _fail(failures, "shadow_membership_condition_invalid")
    if (
        report.get("production_integration_allowed") is not False
        or report.get("ranking_integration") != "disabled"
    ):
        _fail(failures, "production_integration_not_disabled")
    if (
        method.get("weight") != 2.0
        or method.get("top_n") != 3
        or (
            "one_way_cost_bps" in method
            and method.get("one_way_cost_bps") != 10.0
        )
    ):
        _fail(failures, "fixed_evaluation_assumptions_changed")
    diagnostics = dict(evaluation.get("diagnostics") or {})
    if (
        "one_way_cost_bps" not in method
        or not {"significance", "stability", "cost"} <= set(diagnostics)
    ):
        _fail(failures, "missing_p1_diagnostics")

    if (
        summary.get("evaluated_days") != len(daily)
        or data_audit.get("paired_days") != len(daily)
    ):
        _fail(failures, "paired_day_count_mismatch")
    current_dates = [str(row.get("trade_date")) for row in daily]
    if len(set(current_dates)) != len(current_dates):
        _fail(failures, "duplicate_paired_days")

    for row in daily:
        pair_date = str(row.get("trade_date"))
        expected_next = DEFAULT_CN_CALENDAR.next_trading_day(
            date.fromisoformat(pair_date)
        ).isoformat()
        if row.get("next_date") != expected_next:
            _fail(failures, "paired_day_label_mismatch")
        audit = audit_by_date.get(pair_date)
        if audit is None:
            _fail(failures, "paired_day_audit_missing")
            continue
        if audit.get("skip_reason"):
            _fail(failures, "paired_day_has_skip_reason")
        snapshots = {
            audit.get("radar_snapshot_id"),
            audit.get("stockdb_snapshot_id"),
            audit.get("membership_snapshot_id"),
        }
        if None in snapshots or len(snapshots) != 1:
            _fail(failures, "paired_day_snapshot_mismatch")

    waiting_for_next_label = None
    current_audit = audit_by_date.get(trade_date)
    if current_audit is None:
        _fail(failures, "missing_current_day_audit")
    elif current_audit.get("skip_reason") == "missing_next_day_em_label":
        expected_next = DEFAULT_CN_CALENDAR.next_trading_day(
            date.fromisoformat(trade_date)
        ).isoformat()
        if current_audit.get("expected_next_date") != expected_next:
            _fail(failures, "current_label_date_mismatch")
        waiting_for_next_label = {
            "trade_date": trade_date,
            "expected_next_date": current_audit.get("expected_next_date"),
        }
    elif current_audit.get("skip_reason"):
        _fail(failures, "current_day_not_pit_eligible")

    if reconcile.get("trade_date") != trade_date:
        _fail(failures, "same_day_quality_date_mismatch")
    if reconcile.get("membership_condition") != "point_in_time_snapshot":
        _fail(failures, "same_day_quality_not_point_in_time")
    if (reconcile.get("metrics") or {}).get("gate_passed") is not True:
        _fail(failures, "same_day_quality_gate_failed")
    if reconcile.get("ranking_integration") != "disabled":
        _fail(failures, "production_integration_not_disabled")

    previous_dates = {
        str(row.get("trade_date"))
        for row in (previous_report or {}).get("evaluation", {}).get("daily", [])
    }
    new_pair_dates = sorted(set(current_dates) - previous_dates)
    expected_pair_dates = []
    for row in (previous_report or {}).get("data_audit", {}).get("daily_audit", []):
        if (
            row.get("skip_reason") == "missing_next_day_em_label"
            and row.get("expected_next_date") == trade_date
        ):
            expected_pair_dates.append(str(row.get("trade_date")))
            if str(row.get("trade_date")) not in current_dates:
                _fail(failures, "matured_previous_day_not_paired")

    hotspot_summary = _audit_hotspot(
        failures, hotspot, aggregate, moneyflow, trade_date=trade_date
    )
    gate = dict(evaluation.get("gate") or {})
    return {
        "status": "failed" if failures else "passed",
        "acceptance_scope": "operational_pit_integrity_only",
        "trade_date": trade_date,
        "execution_mode": execution_mode,
        "failures": failures,
        "paired_days": len(daily),
        "new_pair_dates": new_pair_dates,
        "expected_pair_dates": sorted(expected_pair_dates),
        "first_pair_formed": bool(
            previous_report is not None and not previous_dates and new_pair_dates
        ),
        "waiting_for_next_label": waiting_for_next_label,
        "research_gate_pass": gate.get("pass") is True,
        "research_gate_reason": gate.get("reason"),
        **hotspot_summary,
        "production_integration_allowed": False,
        "ranking_integration": "disabled",
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _previous_report_path(shadow_root: Path, d8: str) -> Path | None:
    candidates = []
    for path in shadow_root.glob("through_*/stockdb_theme_shadow_report.json"):
        suffix = path.parent.name.removeprefix("through_")
        if len(suffix) == 8 and suffix.isdigit() and suffix < d8:
            candidates.append((suffix, path))
    return max(candidates)[1] if candidates else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="收盘交易日 YYYYMMDD")
    parser.add_argument(
        "--execution-mode",
        choices=("scheduled", "recovered_offline"),
        default="scheduled",
        help="Distinguish scheduled collection from explicit historical recovery",
    )
    parser.add_argument(
        "--shadow-root",
        type=Path,
        default=_REPO / "outputs/theme_fund/shadow_pit",
    )
    parser.add_argument(
        "--fund-dir",
        type=Path,
        default=_REPO / "outputs/theme_fund/full",
    )
    args = parser.parse_args(argv)
    try:
        d8 = datetime.strptime(args.date.replace("-", ""), "%Y%m%d").strftime(
            "%Y%m%d"
        )
    except ValueError:
        parser.error(f"bad date: {args.date}")
    trade_date = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
    report_path = (
        args.shadow_root / f"through_{d8}" / "stockdb_theme_shadow_report.json"
    )
    if not report_path.is_file():
        print(json.dumps({
            "status": "pending",
            "reason": "shadow_report_not_found",
            "trade_date": trade_date,
            "execution_mode": args.execution_mode,
            "report": str(report_path),
            "production_integration_allowed": False,
        }, ensure_ascii=False, indent=2))
        return 2

    quality_path = args.fund_dir / f"stockdb_em_reconcile_{d8}.json"
    hotspot_path = args.fund_dir / f"stockdb_hotspot_evidence_{d8}.json"
    aggregate_path = args.fund_dir / f"stockdb_tdx_concept_{d8}.json"
    moneyflow_path = args.fund_dir / f"stockdb_moneyflow_{d8}.json"
    previous_path = _previous_report_path(args.shadow_root, d8)
    try:
        for required_path in (
            quality_path,
            hotspot_path,
            aggregate_path,
            moneyflow_path,
        ):
            if not required_path.is_file():
                raise FileNotFoundError(required_path)
        result = audit_close(
            _read_json(report_path),
            _read_json(quality_path),
            _read_json(hotspot_path),
            _read_json(aggregate_path),
            _read_json(moneyflow_path),
            trade_date=trade_date,
            previous_report=_read_json(previous_path) if previous_path else None,
            execution_mode=args.execution_mode,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        result = {
            "status": "failed",
            "acceptance_scope": "operational_pit_integrity_only",
            "trade_date": trade_date,
            "error": str(exc),
            "production_integration_allowed": False,
        }
    result["execution_mode"] = args.execution_mode
    result["artifacts"] = {
        "shadow_report": str(report_path),
        "quality_report": str(quality_path),
        "hotspot_evidence": str(hotspot_path),
        "stockdb_aggregate": str(aggregate_path),
        "stockdb_moneyflow": str(moneyflow_path),
        "previous_shadow_report": str(previous_path) if previous_path else None,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
