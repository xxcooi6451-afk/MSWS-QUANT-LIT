"""全成分热点证据卡：TDX 时点成分 × 涨停事件 × StockDB 资金。"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from quant.analysis.hotspot_evidence import build_hotspot_evidence
from quant.analysis.stockdb_fund_flow import normalize_stockdb_rows
from quant.data.tdx_concept_store import ConceptSnapshotNotFound, TdxConceptStore


def _row(code: str, *, main: float, mid: float, small: float):
    return {
        "code": code,
        "date": 20261119,
        "main_net": main,
        "jumbo_net": main * 0.6,
        "big_net": main * 0.4,
        "mid_net": mid,
        "small_net": small,
    }


def _database(path):
    with TdxConceptStore(path) as store:
        for concept_id, name, codes in (
            ("GN:银行", "银行", ("000001", "000002", "000003")),
            ("GN:科技", "科技", ("000004", "000005")),
        ):
            store.conn.execute(
                "INSERT INTO concept(concept_id, name, kind, source, member_count, "
                "updated_at) VALUES (?, ?, 'GN', 'test', ?, 't')",
                (concept_id, name, len(codes)),
            )
            for code in codes:
                store.conn.execute(
                    "INSERT INTO stock_concept(code, concept_id) VALUES (?, ?)",
                    (code, concept_id),
                )
        for code, lbts in (
            ("000001", 2), ("000004", 1), ("000005", 3), ("000999", 1)
        ):
            store.conn.execute(
                "INSERT INTO zt_event(date, code, name, market, lbts, source) "
                "VALUES ('2026-11-19', ?, '', 'sz', ?, 'test')",
                (code, lbts),
            )
        store.conn.commit()
        with patch(
            "quant.data.tdx_concept_store._now",
            return_value="2026-11-19T15:00:00Z",
        ):
            return store.capture_current_snapshot(
                source_snapshot_at="2026-11-19T15:00:00Z"
            )


def test_full_membership_evidence_separates_funds_and_preserves_quality(tmp_path):
    db = tmp_path / "evidence.db"
    snapshot = _database(db)
    stocks = normalize_stockdb_rows([
        _row("000001", main=1_000_000, mid=-100_000, small=-200_000),
        _row("000002", main=2_000_000, mid=100_000, small=200_000),
        _row("000004", main=4_000_000, mid=-400_000, small=-500_000),
        _row("000005", main=6_000_000, mid=500_000, small=600_000),
    ], "20261119")

    result = build_hotspot_evidence(
        stocks, db, "20261119", top_n=2, min_coverage=0.8
    )

    assert result["ranking_integration"] == "disabled"
    assert result["tradeability"] == "not_evaluated"
    assert result["limit_up_total"] == 4
    assert result["data_sources"]["membership_snapshot_id"] == snapshot["snapshot_id"]
    assert result["data_sources"]["flow_contract_version"] == (
        "main_xl_l_retail_m_s.v1"
    )

    tech, bank = result["concepts"]
    assert tech["name"] == "科技"
    assert tech["member_count"] == 2
    assert tech["limit_up_count"] == 2
    assert tech["limit_up_ratio"] == 1.0
    assert tech["max_lbts"] == 3
    assert tech["first_board_count"] == 1
    assert tech["high_board_count"] == 1
    assert tech["main_force_inflow"] == pytest.approx(10_000_000)
    assert tech["retail_inflow"] == pytest.approx(200_000)
    assert tech["main_retail_diff"] == pytest.approx(9_800_000)
    assert tech["coverage_rate"] == 1.0
    assert tech["lifecycle"] == "not_evaluated"
    assert tech["tradeability"] == "not_evaluated"
    for field in (
        "touched_limit_count",
        "opened_limit_count",
        "promote_rate",
        "streak",
        "max_streak",
    ):
        assert tech[field] is None
    assert "score" not in tech

    assert bank["member_count"] == 3
    assert bank["limit_up_count"] == 1
    assert bank["covered_members"] == 2
    assert bank["missing_codes"] == ["000003"]
    assert bank["fund_status"] == "partial"
    assert result["status"] == "degraded"


def test_lifecycle_reuses_mature_structure_and_preserves_zero_values(tmp_path):
    db = tmp_path / "evidence.db"
    _database(db)
    stocks = normalize_stockdb_rows([
        _row("000001", main=1_000_000, mid=0, small=0),
        _row("000004", main=4_000_000, mid=0, small=0),
        _row("000005", main=6_000_000, mid=0, small=0),
    ], "20261119")

    result = build_hotspot_evidence(
        stocks,
        db,
        "20261119",
        top_n=2,
        structure_by_concept={
            "GN:科技": {
                "touched_limit_count": 3,
                "opened_limit_count": 1,
                "promote_rate": 0.6,
                "streak": 3,
                "max_streak": 3,
                "active": True,
                "tag": "分歧转一致",
                "zt_prev": 1,
                "break_rate": 0.2,
            },
            "GN:银行": {
                "touched_limit_count": 0,
                "opened_limit_count": 0,
                "promote_rate": 0.0,
                "streak": 0,
            },
        },
    )

    tech, bank = result["concepts"]
    assert tech["lifecycle"] == "ferment"
    assert tech["touched_limit_count"] == 3
    assert tech["opened_limit_count"] == 1
    assert tech["promote_rate"] == pytest.approx(0.6)
    assert tech["streak"] == 3
    assert tech["max_streak"] == 3
    assert bank["lifecycle"] == "not_evaluated"
    assert bank["touched_limit_count"] == 0
    assert bank["opened_limit_count"] == 0
    assert bank["promote_rate"] == 0.0
    assert bank["streak"] == 0
    assert bank["max_streak"] is None
    assert [card["name"] for card in result["concepts"]] == ["科技", "银行"]
    assert result["ranking_integration"] == "disabled"
    assert result["lifecycle"] == "not_evaluated"


def test_evidence_does_not_fall_back_to_current_membership(tmp_path):
    db = tmp_path / "unknown.db"
    _database(db)

    with pytest.raises(ConceptSnapshotNotFound, match="2026-11-18"):
        build_hotspot_evidence([], db, "20261118")
