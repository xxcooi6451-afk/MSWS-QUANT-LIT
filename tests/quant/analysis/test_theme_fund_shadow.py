"""Offline tests for StockDB theme-fund shadow evaluation."""
from __future__ import annotations

import json
import math
import sys

import pytest

from quant.analysis.theme_fund_shadow import enrich_shadow_day, evaluate_shadow


def _item(name: str, *, flow: float, next_pct: float, score: float) -> dict:
    return {
        "name": name,
        "base_score": score,
        "stockdb_net_inflow": flow,
        "em_pct": 0.0,
        "member_count": 10,
        "next_pct": next_pct,
    }


def _shadow_delta_day(index: int, shadow_next_pct: float) -> dict:
    return {
        "trade_date": f"2026-01-{index + 1:02d}",
        "next_date": f"2026-02-{index + 1:02d}",
        "items": [
            _item("A", flow=0, next_pct=0, score=100),
            {
                **_item("B", flow=1e9, next_pct=shadow_next_pct, score=90),
                "member_count": 40,
            },
            _item("C", flow=0, next_pct=0, score=80),
            _item("D", flow=0, next_pct=0, score=70),
            {
                **_item("E", flow=0, next_pct=0, score=60),
                "member_count": 20,
                "em_pct": 1.0,
            },
            {
                **_item("F", flow=0, next_pct=0, score=50),
                "member_count": 30,
                "em_pct": -1.0,
            },
        ],
    }


def test_residualization_removes_size_and_same_day_return() -> None:
    rows = []
    for index, members in enumerate((10, 20, 30, 40, 50, 60)):
        pct = float(index % 2)
        rows.append({
            "name": f"T{index}",
            "base_score": 50.0,
            "stockdb_net_inflow": (
                math.expm1(math.log1p(members) + pct) * 1e8
            ),
            "em_pct": pct,
            "member_count": members,
            "next_pct": float(index),
        })

    enriched = enrich_shadow_day(rows, weight=2.0)

    assert max(abs(row["fund_residual"]) for row in enriched) < 1e-8
    assert max(abs(row["fund_z"]) for row in enriched) < 1e-8
    assert all(row["shadow_score"] == row["base_score"] for row in enriched)


def test_fixed_weight_shadow_changes_topn_and_turnover() -> None:
    def day(d8: str, next_d8: str, fourth: str) -> dict:
        return {
            "trade_date": d8,
            "next_date": next_d8,
            "items": [
                _item("A", flow=0, next_pct=0, score=100),
                _item("B", flow=0, next_pct=0, score=90),
                _item("C", flow=0, next_pct=0, score=80),
                {
                    **_item(fourth, flow=1e9, next_pct=10, score=70),
                    "member_count": 40,
                },
                {
                    **_item("E", flow=0, next_pct=0, score=60),
                    "member_count": 20,
                    "em_pct": 1.0,
                },
                {
                    **_item("F", flow=0, next_pct=0, score=50),
                    "member_count": 30,
                    "em_pct": -1.0,
                },
            ],
        }

    report = evaluate_shadow([
        day("2026-01-01", "2026-01-02", "D"),
        day("2026-01-02", "2026-01-03", "E"),
    ], weight=100.0, top_n=3)

    first = report["daily"][0]
    assert first["baseline_top_names"] == ["A", "B", "C"]
    assert first["shadow_top_names"][0] == "D"
    assert first["baseline_top_return"] == 0
    assert first["shadow_top_return"] == pytest.approx(10 / 3)
    assert report["summary"]["baseline_top_turnover"] == 0
    assert report["summary"]["shadow_top_turnover"] == pytest.approx(1 / 3)
    assert report["summary"]["top_return_delta"] == pytest.approx(10 / 3)
    assert report["summary"]["incremental_ic"] > 0

    first, second = report["daily"]
    assert first["baseline_top_turnover"] == 1.0
    assert first["shadow_top_turnover"] == 1.0
    assert first["top_return_delta_net"] == first["top_return_delta"]
    assert second["baseline_top_turnover"] == 0.0
    assert second["shadow_top_turnover"] == pytest.approx(1 / 3)
    assert second["top_return_delta_net"] == pytest.approx(10 / 3 - 0.1 / 3)
    cost = report["diagnostics"]["cost"]
    assert cost["one_way_cost_bps"] == 10.0
    assert cost["baseline_top_return_net"] == pytest.approx(-0.05)
    assert cost["shadow_top_return_net"] == pytest.approx(3.2666666667)
    assert cost["top_return_delta_net"] == pytest.approx(10 / 3 - 1 / 60)
    assert cost["incremental_cost_drag"] == pytest.approx(1 / 60)
    net_significance = report["diagnostics"]["significance"][
        "top_return_delta_net"
    ]
    assert net_significance["status"] == "insufficient_sample"
    assert net_significance["mean"] == pytest.approx(10 / 3 - 1 / 60)


def test_zero_cost_matches_gross_increment_and_negative_cost_is_rejected() -> None:
    days = [_shadow_delta_day(index, 1.0) for index in range(2)]

    report = evaluate_shadow(days, weight=100.0, top_n=1, cost_bps=0.0)

    assert (
        report["diagnostics"]["cost"]["top_return_delta_net"]
        == report["summary"]["top_return_delta"]
    )
    with pytest.raises(ValueError, match="cost_bps"):
        evaluate_shadow([], cost_bps=-0.01)


def test_research_gate_requires_twenty_paired_days() -> None:
    report = evaluate_shadow([], weight=2.0, top_n=3)

    assert report["summary"]["evaluated_days"] == 0
    significance = report["diagnostics"]["significance"]["top_return_delta"]
    assert significance["status"] == "insufficient_sample"
    assert significance["sample_days"] == 0
    assert significance["significant"] is None
    assert significance["ci_lower"] is None
    assert significance["ci_upper"] is None
    stability = report["diagnostics"]["stability"]
    assert stability["status"] == "insufficient_sample"
    assert stability["stable"] is None
    assert stability["windows"] == []
    assert report["gate"]["pass"] is False
    assert report["gate"]["reason"] == "requires_at_least_20_paired_days"
    assert report["ranking_integration"] == "disabled"


def test_daily_increment_reports_paired_significance_and_confidence_interval() -> None:
    deltas = [1.0, 2.0] * 10
    report = evaluate_shadow(
        [
            _shadow_delta_day(index, delta)
            for index, delta in enumerate(deltas)
        ],
        weight=100.0,
        top_n=1,
    )

    assert [row["top_return_delta"] for row in report["daily"]] == deltas
    significance = report["diagnostics"]["significance"]["top_return_delta"]
    assert significance["status"] == "estimated"
    assert significance["sample_days"] == 20
    assert significance["mean"] == pytest.approx(1.5)
    assert significance["standard_error"] == pytest.approx(math.sqrt(1 / 76))
    assert significance["t_statistic"] == pytest.approx(1.5 * math.sqrt(76))
    assert significance["p_value"] < 0.05
    assert significance["ci_lower"] == pytest.approx(1.2599136753)
    assert significance["ci_upper"] == pytest.approx(1.7400863247)
    assert significance["significant"] is True


def test_cross_window_stability_rejects_one_negative_regime() -> None:
    deltas = [2.0] * 15 + [-1.0] * 5
    report = evaluate_shadow(
        [
            _shadow_delta_day(index, delta)
            for index, delta in enumerate(deltas)
        ],
        weight=100.0,
        top_n=1,
        cost_bps=0.0,
    )

    stability = report["diagnostics"]["stability"]
    assert stability["status"] == "estimated"
    assert stability["window_count"] == 4
    assert [row["sample_days"] for row in stability["windows"]] == [5, 5, 5, 5]
    assert [row["top_return_delta_net"] for row in stability["windows"]] == [
        2.0,
        2.0,
        2.0,
        -1.0,
    ]
    assert stability["positive_net_return_windows"] == 3
    assert stability["positive_incremental_ic_windows"] == 3
    assert stability["positive_net_return_window_share"] == 0.75
    assert stability["worst_net_return"] == -1.0
    assert stability["stable"] is False
    assert report["diagnostics"]["significance"][
        "top_return_delta_net"
    ]["significant"] is True
    assert report["gate"]["pass"] is False
    assert report["gate"]["reason"] == "cross_window_stability_not_established"


def test_research_gate_accepts_only_significant_stable_net_increment() -> None:
    report = evaluate_shadow(
        [
            _shadow_delta_day(index, delta)
            for index, delta in enumerate([1.0, 2.0] * 10)
        ],
        weight=100.0,
        top_n=1,
        cost_bps=0.0,
    )

    assert report["diagnostics"]["stability"]["stable"] is True
    assert report["gate"] == {
        "pass": True,
        "reason": "positive_significant_stable_net_increment",
    }
    assert report["ranking_integration"] == "disabled"


def test_zero_variance_increment_is_not_declared_significant() -> None:
    report = evaluate_shadow(
        [_shadow_delta_day(index, 1.0) for index in range(20)],
        weight=100.0,
        top_n=1,
        cost_bps=0.0,
    )

    significance = report["diagnostics"]["significance"]["top_return_delta_net"]
    assert significance["status"] == "zero_variance"
    assert significance["significant"] is None
    assert report["gate"]["pass"] is False
    assert report["gate"]["reason"] == "net_increment_not_statistically_significant"


def test_shadow_dataset_rejects_label_after_expected_next_trade_day(
    tmp_path, monkeypatch
) -> None:
    from scripts import stockdb_theme_fund_shadow as shadow

    d8 = "20260102"  # Friday; the expected next trading day is Monday 2026-01-05.
    (tmp_path / f"stockdb_tdx_concept_{d8}.json").write_text(
        '{"items": []}', encoding="utf-8"
    )
    monkeypatch.setattr(shadow.tr, "_load_concept_fund_history", lambda: {
        "2026-01-02": {},
        "2026-01-06": {},
    })
    monkeypatch.setattr(
        shadow.tr, "list_ladder_dates", lambda limit=80: [d8][:limit]
    )
    monkeypatch.setattr(shadow.tr, "get_theme_radar", lambda **_kwargs: {
        "fund_snapshot_date": "2026-01-02",
        "themes": [],
    })

    days, audit = shadow.build_dataset(
        fund_dir=tmp_path,
        start=d8,
        end=d8,
        candidate_limit=80,
    )

    assert days == []
    day_audit = audit["daily_audit"][0]
    assert day_audit["skip_reason"] == "missing_next_day_em_label"
    assert day_audit["expected_next_date"] == "2026-01-05"


def _aligned_shadow_inputs(
    tmp_path,
    monkeypatch,
    *,
    stockdb_meta: dict,
    radar_mode: str = "point_in_time",
    radar_snapshot_id: str | None = "tdx-shared",
):
    from scripts import stockdb_theme_fund_shadow as shadow

    d8 = "20260102"
    names = ["A", "B", "C", "D", "E"]
    (tmp_path / f"stockdb_tdx_concept_{d8}.json").write_text(json.dumps({
        "meta": stockdb_meta,
        "items": [{
            "name": name,
            "net_inflow": float(index + 1),
            "large_force_inflow": float(index + 1),
            "coverage_rate": 1.0,
            "declared_member_count": 10,
        } for index, name in enumerate(names)],
    }), encoding="utf-8")
    monkeypatch.setattr(shadow.tr, "_load_concept_fund_history", lambda: {
        "2026-01-02": {
            name: {"name": name, "pct": float(index)}
            for index, name in enumerate(names)
        },
        "2026-01-05": {
            name: {"name": name, "pct": float(index + 1)}
            for index, name in enumerate(names)
        },
    })
    monkeypatch.setattr(
        shadow.tr, "list_ladder_dates", lambda limit=80: [d8][:limit]
    )
    monkeypatch.setattr(shadow.tr, "get_theme_radar", lambda **_kwargs: {
        "fund_snapshot_date": "2026-01-02",
        "membership_mode": radar_mode,
        "membership_status": "available",
        "membership_snapshot": (
            {"snapshot_id": radar_snapshot_id} if radar_snapshot_id else None
        ),
        "themes": [
            {"name": name, "score": 100 - index}
            for index, name in enumerate(names)
        ],
    })
    return d8


def test_shadow_dataset_records_a_shared_point_in_time_snapshot(
    tmp_path, monkeypatch
) -> None:
    from scripts import stockdb_theme_fund_shadow as shadow

    d8 = _aligned_shadow_inputs(
        tmp_path,
        monkeypatch,
        stockdb_meta={
            "membership_mode": "point_in_time",
            "membership_snapshot": {"snapshot_id": "tdx-shared"},
        },
    )

    days, audit = shadow.build_dataset(
        fund_dir=tmp_path,
        start=d8,
        end=d8,
        candidate_limit=80,
    )

    assert len(days) == 1
    assert days[0]["membership_snapshot_id"] == "tdx-shared"
    assert audit["paired_days"] == 1
    assert audit["membership_condition"] == "point_in_time_snapshot"
    assert audit["daily_audit"][0].get("skip_reason") is None
    assert audit["daily_audit"][0]["membership_snapshot_id"] == "tdx-shared"


@pytest.mark.parametrize(
    ("stockdb_meta", "radar_snapshot_id", "expected_reason"),
    [
        ({}, "tdx-shared", "stockdb_membership_not_point_in_time"),
        (
            {
                "membership_mode": "point_in_time",
                "membership_snapshot": {"snapshot_id": "tdx-shared"},
            },
            None,
            "missing_radar_membership_snapshot",
        ),
        (
            {
                "membership_mode": "point_in_time",
                "membership_snapshot": {"snapshot_id": "tdx-shared"},
            },
            "tdx-other",
            "membership_snapshot_mismatch",
        ),
    ],
)
def test_shadow_dataset_rejects_unverifiable_point_in_time_membership(
    tmp_path,
    monkeypatch,
    stockdb_meta,
    radar_snapshot_id,
    expected_reason,
) -> None:
    from scripts import stockdb_theme_fund_shadow as shadow

    d8 = _aligned_shadow_inputs(
        tmp_path,
        monkeypatch,
        stockdb_meta=stockdb_meta,
        radar_snapshot_id=radar_snapshot_id,
    )

    days, audit = shadow.build_dataset(
        fund_dir=tmp_path,
        start=d8,
        end=d8,
        candidate_limit=80,
    )

    assert days == []
    assert audit["paired_days"] == 0
    assert audit["daily_audit"][0]["skip_reason"] == expected_reason


def test_shadow_current_mode_is_explicitly_conditional(tmp_path, monkeypatch) -> None:
    from scripts import stockdb_theme_fund_shadow as shadow

    d8 = _aligned_shadow_inputs(
        tmp_path,
        monkeypatch,
        stockdb_meta={},
        radar_mode="current",
        radar_snapshot_id=None,
    )

    days, audit = shadow.build_dataset(
        fund_dir=tmp_path,
        start=d8,
        end=d8,
        candidate_limit=80,
        membership_mode="current",
    )

    assert len(days) == 1
    assert days[0]["membership_condition"] == "conditional_current_membership"
    assert audit["membership_condition"] == "conditional_current_membership"


def test_shadow_cli_marks_current_report_as_conditional(tmp_path, monkeypatch) -> None:
    from scripts import stockdb_theme_fund_shadow as shadow

    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "outputs" / "theme_fund" / "shadow_current"
    monkeypatch.setattr(sys, "argv", [
        "stockdb_theme_fund_shadow.py",
        "--fund-dir", str(tmp_path / "empty"),
        "--membership-mode", "current",
        "--cost-bps", "12.5",
    ])

    assert shadow.main() == 0
    report = json.loads((out_dir / "stockdb_theme_shadow_report.json").read_text(
        encoding="utf-8"
    ))
    markdown = (out_dir / "stockdb_theme_shadow_report.md").read_text(
        encoding="utf-8"
    )
    assert report["research_only"] is True
    assert report["membership_condition"] == "conditional_current_membership"
    assert report["production_integration_allowed"] is False
    assert report["evaluation"]["method"]["one_way_cost_bps"] == 12.5
    assert report["evaluation"]["diagnostics"]["cost"][
        "one_way_cost_bps"
    ] == 12.5
    assert report["evaluation"]["diagnostics"]["stability"][
        "stable"
    ] is None
    assert "conditional current-membership research" in markdown
    assert "One-way cost assumption: **12.5 bps**" in markdown
    assert "Net increment significance: `insufficient_sample`" in markdown
    assert "Cross-window stability: `insufficient_sample`" in markdown

    monkeypatch.setattr(sys, "argv", [
        "stockdb_theme_fund_shadow.py",
        "--fund-dir", str(tmp_path / "empty"),
    ])
    assert shadow.main() == 0
    pit_report = json.loads(
        (
            tmp_path
            / "outputs"
            / "theme_fund"
            / "shadow_pit"
            / "stockdb_theme_shadow_report.json"
        ).read_text(encoding="utf-8")
    )
    assert pit_report["membership_condition"] == "point_in_time_snapshot"
    assert not (tmp_path / "outputs" / "theme_fund" / "shadow").exists()
