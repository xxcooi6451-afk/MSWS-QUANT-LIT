"""StockDB 个股资金 -> 通达信概念资金 -> 东财对账的离线测试。"""
from __future__ import annotations

import json
import sqlite3
from unittest.mock import patch

import pytest

from quant.analysis.stockdb_fund_flow import (
    DIRECTION_SCHEMA_VERSION,
    FLOW_FIELDS,
    StockDBFundFlowError,
    aggregate_tdx_concepts,
    attach_flow_direction,
    compare_with_em,
    fetch_stockdb_moneyflow,
    load_em_concept_snapshot,
    narrow_concept_slice,
    normalize_stockdb_rows,
    summarize_reconcile_reports,
    write_json_atomic,
)
from quant.data.tdx_concept_store import TdxConceptStore


def _row(code: str, **overrides):
    row = {
        "code": code,
        "date": 20261119,
        "main_net": 1_500_000.0,
        "jumbo_net": 1_000_000.0,
        "big_net": 500_000.0,
        "mid_net": -100_000.0,
        "small_net": 200_000.0,
        "main_in": 2_000_000.0,
        "main_out": 500_000.0,
        "retail_in": 300_000.0,
        "retail_out": 200_000.0,
    }
    row.update(overrides)
    return row


def test_normalize_separates_main_force_and_retail_net_inflow():
    out = normalize_stockdb_rows([_row("000001")], "20261119")

    assert out[0]["code"] == "000001"
    assert out[0]["super_inflow"] == pytest.approx(1_000_000)
    assert out[0]["big_inflow"] == pytest.approx(500_000)
    assert out[0]["mid_inflow"] == pytest.approx(-100_000)
    assert out[0]["small_inflow"] == pytest.approx(200_000)
    assert out[0]["main_force_inflow"] == pytest.approx(1_500_000)
    assert out[0]["retail_inflow"] == pytest.approx(100_000)
    assert out[0]["large_force_inflow"] == pytest.approx(1_500_000)
    assert out[0]["net_inflow"] == pytest.approx(1_500_000)
    assert out[0]["main_force_diff"] == pytest.approx(0)
    assert out[0]["unit"] == "CNY"
    assert out[0]["source"] == "stockdb_moneyflow"


def test_normalize_preserves_main_amount_when_it_differs_from_xl_plus_l():
    row = normalize_stockdb_rows(
        [_row("000001", main_net=1_600_000.0)], "20261119"
    )[0]
    assert row["net_inflow"] == pytest.approx(1_600_000)
    assert row["main_force_inflow"] == pytest.approx(1_500_000)
    assert row["retail_inflow"] == pytest.approx(100_000)
    assert row["large_force_inflow"] == pytest.approx(1_500_000)
    assert row["main_force_diff"] == pytest.approx(100_000)


def test_normalize_rejects_duplicate_stock_instead_of_double_counting():
    with pytest.raises(StockDBFundFlowError, match="duplicate"):
        normalize_stockdb_rows([_row("000001"), _row("000001.XSHE")], "20261119")


def test_normalize_rejects_wrong_date_and_missing_required_fields():
    with pytest.raises(StockDBFundFlowError, match="date"):
        normalize_stockdb_rows([_row("000001", date="2026-11-18")], "20261119")
    bad = _row("000001")
    del bad["jumbo_net"]
    with pytest.raises(StockDBFundFlowError, match="jumbo_net"):
        normalize_stockdb_rows([bad], "20261119")


def test_normalize_rejects_non_finite_amounts():
    with pytest.raises(StockDBFundFlowError, match="main_net"):
        normalize_stockdb_rows(
            [_row("000001", main_net=float("nan"))], "20261119"
        )


def test_aggregate_can_use_point_in_time_tdx_membership(tmp_path):
    concept_db = tmp_path / "pit-concept.db"
    with TdxConceptStore(concept_db) as store:
        store.conn.execute(
            "INSERT INTO concept(concept_id, name, kind, source, member_count, "
            "updated_at) VALUES ('GN:银行', '银行', 'GN', 'test', 1, 't')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES ('000001', 'GN:银行')"
        )
        store.conn.commit()
        with patch(
            "quant.data.tdx_concept_store._now",
            return_value="2026-11-19T15:00:00Z",
        ):
            snapshot = store.capture_current_snapshot(
                source_snapshot_at="2026-11-19T15:00:00Z"
            )
        store.conn.execute("DELETE FROM stock_concept")
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES ('000002', 'GN:银行')"
        )
        store.conn.commit()

    stocks = normalize_stockdb_rows(
        [_row("000001"), _row("000002", main_net=7.0)], "20261119"
    )
    aggregated, meta = aggregate_tdx_concepts(
        stocks, concept_db, "20261119", point_in_time=True
    )

    assert aggregated[0]["member_count"] == 1
    assert aggregated[0]["covered_members"] == 1
    assert aggregated[0]["main_force_inflow"] == pytest.approx(1_500_000)
    assert aggregated[0]["retail_inflow"] == pytest.approx(100_000)
    assert aggregated[0]["membership_snapshot_id"] == snapshot["snapshot_id"]
    assert meta["membership_mode"] == "point_in_time"


def test_fetch_stockdb_chunks_codes_and_validates_business_errors():
    class FakeQuery:
        def __init__(self, response):
            self.response = response

        def do(self):
            return self.response

    class FakeRD:
        def __init__(self):
            self.calls = []

        def get(self, table, codes, date):
            self.calls.append((table, codes, date))
            rows = [[f"资金流:{code}:{date}", _row(code)] for code in codes.split(",")]
            return FakeQuery(rows)

    rd = FakeRD()
    raw, meta = fetch_stockdb_moneyflow(
        rd, ["000001", "600000", "000002"], "20261119", chunk_size=2
    )

    assert len(raw) == 3
    assert meta["chunks"] == 2
    assert [len(call[1].split(",")) for call in rd.calls] == [2, 1]
    assert all(call[0] == "资金流" and call[2] == "20261119" for call in rd.calls)

    class ErrorRD:
        def get(self, table, codes, date):
            _ = table, codes, date
            return FakeQuery({"error": "local read failed"})

    with pytest.raises(StockDBFundFlowError, match="local read failed"):
        fetch_stockdb_moneyflow(ErrorRD(), ["000001"], "20261119")


def test_fetch_stockdb_retries_then_raises():
    class FailingRD:
        def __init__(self):
            self.calls = 0

        def get(self, table, codes, date):
            _ = table, codes, date
            self.calls += 1
            raise RuntimeError("temporary")

    rd = FailingRD()
    with pytest.raises(StockDBFundFlowError, match="temporary"):
        fetch_stockdb_moneyflow(
            rd, ["000001"], "20261119", retries=2, sleep_fn=lambda _: None
        )
    assert rd.calls == 3


def test_fetch_stockdb_accepts_single_dict_response():
    class Query:
        def do(self):
            return _row("000001")

    class RD:
        def get(self, table, codes, date):
            _ = table, codes, date
            return Query()

    rows, meta = fetch_stockdb_moneyflow(RD(), ["000001"], "20261119")
    assert rows[0]["code"] == "000001"
    assert meta["raw_amount_unit"] == "CNY"


def _concept_db(tmp_path):
    path = tmp_path / "concept.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE stock(code TEXT PRIMARY KEY, market TEXT, name TEXT);
        CREATE TABLE concept(
            concept_id TEXT PRIMARY KEY, name TEXT, kind TEXT,
            source TEXT, member_count INTEGER
        );
        CREATE TABLE stock_concept(code TEXT, concept_id TEXT);
        INSERT INTO stock VALUES
            ('000001', 'sz', '平安银行'), ('600000', 'sh', '浦发银行'),
            ('000002', 'sz', '万科A');
        INSERT INTO concept VALUES
            ('GN:银行', '银行', 'GN', 'test', 3),
            ('GN:空板块', '空板块', 'GN', 'test', 0),
            ('HY:银行', '银行', 'HY', 'test', 1);
        INSERT INTO stock_concept VALUES
            ('000001', 'GN:银行'), ('600000', 'GN:银行'),
            ('000002', 'GN:银行'), ('000001', 'HY:银行');
        """
    )
    conn.commit()
    conn.close()
    return path


def test_aggregate_tdx_concepts_sums_only_gn_and_reports_coverage(tmp_path):
    stocks = normalize_stockdb_rows(
        [_row("000001"), _row("600000")], "20261119"
    )
    out, meta = aggregate_tdx_concepts(stocks, _concept_db(tmp_path), "20261119")

    assert meta["concept_count"] == 2
    assert meta["layer"] == "L2"
    assert meta["direction_schema_version"] == DIRECTION_SCHEMA_VERSION
    assert meta["multi_membership_overlap"] is True
    bank = next(row for row in out if row["concept_id"] == "GN:银行")
    assert bank["member_count"] == 3
    assert bank["covered_members"] == 2
    assert bank["coverage_rate"] == pytest.approx(2 / 3)
    assert bank["missing_codes"] == ["000002"]
    assert bank["super_inflow"] == pytest.approx(2_000_000)
    assert bank["net_inflow"] == pytest.approx(3_000_000)
    assert bank["main_force_inflow"] == pytest.approx(3_000_000)
    assert bank["retail_inflow"] == pytest.approx(200_000)
    assert bank["large_force_inflow"] == pytest.approx(3_000_000)
    assert bank["main_in"] == pytest.approx(4_000_000)
    assert bank["main_out"] == pytest.approx(1_000_000)
    assert bank["flow_direction"] == "inflow"
    assert bank["layer"] == "L2"
    assert bank["source"] == "stockdb_moneyflow+tdx_GN"
    empty = next(row for row in out if row["concept_id"] == "GN:空板块")
    assert empty["net_inflow"] is None
    assert empty["main_force_inflow"] is None
    assert empty["retail_inflow"] is None
    assert empty["coverage_rate"] == 0
    assert empty["flow_direction"] == "unknown"


def test_aggregate_hy_layer_and_narrow_slice(tmp_path):
    stocks = normalize_stockdb_rows([_row("000001")], "20261119")
    concept_db = _concept_db(tmp_path)
    out, meta = aggregate_tdx_concepts(
        stocks, concept_db, "20261119", kind="HY"
    )
    assert meta["kind"] == "HY"
    assert meta["layer"] == "L1"
    assert out[0]["concept_id"] == "HY:银行"
    assert out[0]["layer"] == "L1"
    assert out[0]["main_in"] == pytest.approx(2_000_000)

    gn, _ = aggregate_tdx_concepts(stocks, concept_db, "20261119")
    narrow = narrow_concept_slice(gn, min_members=1, max_members=10)
    assert all(1 <= int(r["member_count"]) <= 10 for r in narrow)


def test_attach_flow_direction_thresholds():
    row = attach_flow_direction({"main_in": 60.0, "main_out": 40.0})
    assert row["flow_direction"] == "inflow"
    bal = attach_flow_direction({"main_in": 51.0, "main_out": 49.0})
    assert bal["flow_direction"] == "balanced"
    unk = attach_flow_direction({})
    assert unk["flow_direction"] == "unknown"


def test_compare_with_em_matches_alias_and_computes_quality_metrics():
    aggregated = [
        {
            "concept_id": "GN:AI应用", "name": "AI应用", "member_count": 10,
            "covered_members": 9, "coverage_rate": 0.9, "net_inflow": 100.0,
            "large_force_inflow": 80.0,
        },
        {
            "concept_id": "GN:机器人", "name": "机器人", "member_count": 10,
            "covered_members": 8, "coverage_rate": 0.8, "net_inflow": -50.0,
            "large_force_inflow": -20.0,
        },
        {
            "concept_id": "GN:低覆盖", "name": "低覆盖", "member_count": 10,
            "covered_members": 1, "coverage_rate": 0.1, "net_inflow": 999.0,
            "large_force_inflow": 999.0,
        },
    ]
    em = [
        {"name": "人工智能", "net_inflow": 120.0, "super_inflow": 50.0,
         "big_inflow": 40.0},
        {"name": "机器人概念", "net_inflow": -30.0, "super_inflow": -5.0,
         "big_inflow": -10.0},
        {"name": "低覆盖", "net_inflow": 999.0, "super_inflow": 0.0,
         "big_inflow": 0.0},
        {"name": "东财独有", "net_inflow": 1.0},
    ]
    aliases = {"人工智能": "AI应用"}

    report = compare_with_em(
        aggregated, em, "20261119", alias_map=aliases, min_coverage=0.8
    )

    metrics = report["metrics"]
    assert metrics["em_count"] == 4
    assert metrics["matched_count"] == 3
    assert metrics["eligible_count"] == 2
    assert metrics["sign_agree_rate"] == 1.0
    assert metrics["pearson"] == pytest.approx(1.0)
    assert metrics["large_force_sign_agree_rate"] == 1.0
    assert metrics["name_match_rate"] == pytest.approx(0.75)
    assert metrics["tdx_name_match_rate"] == pytest.approx(1.0)
    assert metrics["mean_coverage_rate"] == pytest.approx(0.85)
    assert report["unmatched_em_names"] == ["东财独有"]
    low = next(row for row in report["items"] if row["name"] == "低覆盖")
    assert low["eligible"] is False


def test_compare_with_em_insufficient_samples_returns_null_statistics():
    report = compare_with_em([], [], "20261119")
    assert report["metrics"]["matched_count"] == 0
    assert report["metrics"]["sign_agree_rate"] is None
    assert report["metrics"]["pearson"] is None
    assert report["metrics"]["gate_passed"] is False


def test_compare_with_em_name_match_excludes_zero_coverage_from_numerator():
    aggregated = [
        {
            "concept_id": "GN:覆盖且匹配", "name": "覆盖且匹配",
            "covered_members": 2, "coverage_rate": 1.0, "net_inflow": 100.0,
        },
        {
            "concept_id": "GN:覆盖未匹配", "name": "覆盖未匹配",
            "covered_members": 1, "coverage_rate": 0.5, "net_inflow": 50.0,
        },
        {
            "concept_id": "GN:零覆盖匹配", "name": "零覆盖匹配",
            "covered_members": 0, "coverage_rate": 0.0, "net_inflow": None,
        },
    ]
    em = [
        {"name": "覆盖且匹配", "net_inflow": 100.0},
        {"name": "零覆盖匹配", "net_inflow": 200.0},
    ]

    report = compare_with_em(aggregated, em, "20261119")

    assert report["metrics"]["matched_count"] == 2
    assert report["metrics"]["tdx_nonempty_count"] == 2
    assert report["metrics"]["tdx_name_match_rate"] == pytest.approx(0.5)


def test_compare_with_em_uses_exact_name_to_resolve_alias_collision():
    aggregated = [{
        "concept_id": "GN:AI应用", "name": "AI应用", "member_count": 10,
        "covered_members": 10, "coverage_rate": 1.0, "net_inflow": 100.0,
        "large_force_inflow": 100.0,
    }]
    em = [
        {"name": "人工智能", "net_inflow": 999.0},
        {"name": "AI应用", "net_inflow": 110.0},
        {"name": "DeepSeek", "net_inflow": 888.0},
    ]
    aliases = {"人工智能": "AI应用", "DeepSeek": "AI应用"}
    report = compare_with_em(aggregated, em, "20261119", alias_map=aliases)
    assert report["items"][0]["em_name"] == "AI应用"
    assert report["items"][0]["eligible"] is True
    assert report["ambiguous_em_names"] == ["AI应用"]
    assert report["metrics"]["excluded_ambiguous_count"] == 0


def test_compare_with_em_excludes_unresolved_alias_collision():
    aggregated = [{
        "concept_id": "GN:AI应用", "name": "AI应用", "member_count": 10,
        "covered_members": 10, "coverage_rate": 1.0, "net_inflow": 100.0,
        "large_force_inflow": 100.0,
    }]
    em = [
        {"name": "人工智能", "net_inflow": 110.0},
        {"name": "DeepSeek", "net_inflow": 120.0},
    ]
    aliases = {"人工智能": "AI应用", "DeepSeek": "AI应用"}
    report = compare_with_em(aggregated, em, "20261119", alias_map=aliases)
    assert report["items"][0]["eligible"] is False
    assert report["items"][0]["exclude_reason"] == "ambiguous_em_alias"
    assert report["metrics"]["excluded_ambiguous_count"] == 1
    assert "ambiguous_em_names" not in report["gate_reasons"]


def _summary_report(date: str, passed: bool = True):
    return {
        "trade_date": date,
        "metrics": {
            "gate_passed": passed,
            "eligible_count": 100,
            "sign_agree_rate": 0.9,
            "pearson": 0.8,
            "mean_coverage_rate": 0.95,
            "tdx_name_match_rate": 0.65,
            "median_magnitude_ratio": 1.2,
        },
        "stock_quality": {
            "normalized_stocks": 5000,
            "stock_coverage_rate": 0.93,
            "main_not_equal_xl_plus_l_count": 0,
        },
    }


def test_summary_distinguishes_five_day_research_gate_from_production():
    dates = ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19"]
    summary = summarize_reconcile_reports([
        _summary_report(date) for date in reversed(dates)
    ])
    assert summary["days"] == 5
    assert summary["gate_passed_days"] == 5
    assert summary["five_day_research_gate_passed"] is True
    assert summary["production_integration_allowed"] is False
    assert summary["metrics"]["sign_agree_rate"]["min"] == 0.9
    assert summary["metrics"]["pearson"]["mean"] == 0.8


def test_summary_does_not_pass_with_fewer_than_five_days():
    summary = summarize_reconcile_reports([
        _summary_report("2026-11-18"), _summary_report("2026-11-19")
    ])
    assert summary["five_day_research_gate_passed"] is False
    assert summary["production_integration_allowed"] is False


def test_load_em_snapshot_requires_requested_date(tmp_path):
    path = tmp_path / "concept_20261119.json"
    path.write_text(json.dumps({
        "trade_date": "2026-11-18", "items": [{"name": "银行"}]
    }), encoding="utf-8")
    with pytest.raises(StockDBFundFlowError, match="does not match"):
        load_em_concept_snapshot(path, "20261119")


def test_write_json_atomic_round_trip(tmp_path):
    path = tmp_path / "nested" / "payload.json"
    write_json_atomic(path, {"ok": True, "items": [1]})
    assert json.loads(path.read_text(encoding="utf-8"))["ok"] is True
    assert list(path.parent.glob("*.tmp")) == []


def test_flow_fields_are_all_present_in_normalized_output():
    row = normalize_stockdb_rows([_row("000001")], "20261119")[0]
    assert set(FLOW_FIELDS) <= set(row)


def test_cli_defaults_to_point_in_time_and_degrades_missing_snapshot(
    tmp_path, capsys
):
    from scripts.stockdb_theme_fund import main

    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps({
        "trade_date": "2026-11-19",
        "fetch_meta": {"requested_stocks": 3},
        "items": [_row("000001"), _row("600000")],
    }), encoding="utf-8")
    out_dir = tmp_path / "out"

    exit_code = main([
        "--date", "20261119", "--input", str(raw_path),
        "--concept-db", str(_concept_db(tmp_path)),
        "--out-dir", str(out_dir),
    ])

    result = json.loads(capsys.readouterr().out)
    # 无 PIT 快照时降级 current 并落盘，门禁可能仍失败 → exit 2
    assert exit_code == 2
    assert result["ok"] is True
    assert result["ranking_integration"] == "disabled"
    concepts = json.loads((out_dir / "stockdb_tdx_concept_20261119.json").read_text(
        encoding="utf-8"
    ))
    assert concepts["meta"]["membership_mode"] == "current"
    assert concepts["meta"]["membership_degraded_from"] == "point_in_time"
    assert (out_dir / "stockdb_tdx_industry_20261119.json").is_file()
    assert (out_dir / "stockdb_tdx_concept_narrow_20261119.json").is_file()


def test_cli_writes_point_in_time_snapshot_metadata(tmp_path):
    from scripts.stockdb_theme_fund import main

    concept_db = _concept_db(tmp_path)
    with TdxConceptStore(concept_db) as store, patch(
        "quant.data.tdx_concept_store._now",
        return_value="2026-11-19T15:00:00Z",
    ):
        snapshot = store.capture_current_snapshot(
            source_snapshot_at="2026-11-19T15:00:00Z"
        )
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps({
        "trade_date": "2026-11-19",
        "fetch_meta": {"requested_stocks": 3},
        "items": [_row("000001"), _row("600000")],
    }), encoding="utf-8")
    out_dir = tmp_path / "out"

    exit_code = main([
        "--date", "20261119", "--input", str(raw_path),
        "--concept-db", str(concept_db), "--out-dir", str(out_dir),
    ])

    assert exit_code == 2
    concepts = json.loads((out_dir / "stockdb_tdx_concept_20261119.json").read_text(
        encoding="utf-8"
    ))
    assert concepts["research_only"] is True
    assert concepts["layer"] == "L2"
    assert concepts["meta"]["membership_mode"] == "point_in_time"
    assert concepts["meta"]["membership_condition"] == "point_in_time_snapshot"
    assert concepts["meta"]["membership_snapshot"]["snapshot_id"] == (
        snapshot["snapshot_id"]
    )
    assert concepts["meta"]["direction_schema_version"] == DIRECTION_SCHEMA_VERSION
    assert concepts["items"][0]["membership_snapshot_id"] == snapshot["snapshot_id"]
    assert concepts["items"][0]["flow_direction"] in {
        "inflow", "outflow", "balanced", "unknown"
    }
    industries = json.loads((out_dir / "stockdb_tdx_industry_20261119.json").read_text(
        encoding="utf-8"
    ))
    assert industries["layer"] == "L1"
    assert industries["meta"]["kind"] == "HY"


def test_cli_replays_raw_cache_and_never_enables_ranking(tmp_path):
    from scripts.stockdb_theme_fund import main

    concept_db = _concept_db(tmp_path)
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps({
        "trade_date": "2026-11-19",
        "fetch_meta": {"requested_stocks": 3},
        "items": [_row("000001"), _row("600000")],
    }), encoding="utf-8")
    em_path = tmp_path / "concept_20261119.json"
    em_path.write_text(json.dumps({
        "trade_date": "2026-11-19",
        "items": [{
            "name": "银行", "net_inflow": 3_100_000,
            "super_inflow": 2_100_000, "big_inflow": 1_000_000,
        }],
    }), encoding="utf-8")
    out_dir = tmp_path / "out"

    exit_code = main([
        "--date", "20261119", "--input", str(raw_path),
        "--concept-db", str(concept_db), "--em-file", str(em_path),
        "--out-dir", str(out_dir), "--membership-mode", "current",
    ])

    # 单一样本不足以通过门禁，但 L1/L2/窄概念与审计产物必须完整落盘。
    assert exit_code == 2
    report = json.loads((out_dir / "stockdb_em_reconcile_20261119.json").read_text(
        encoding="utf-8"
    ))
    assert report["metrics"]["matched_count"] == 1
    assert report["ranking_integration"] == "disabled"
    concepts = json.loads((out_dir / "stockdb_tdx_concept_20261119.json").read_text(
        encoding="utf-8"
    ))
    assert concepts["research_only"] is True
    assert concepts["meta"]["membership_mode"] == "current"
    assert concepts["meta"]["membership_condition"] == (
        "conditional_current_membership"
    )
    assert concepts["meta"]["membership_snapshot"] is None
    bank = next(row for row in concepts["items"] if row["concept_id"] == "GN:银行")
    assert bank["main_force_inflow"] == pytest.approx(3_000_000)
    assert bank["retail_inflow"] == pytest.approx(200_000)
    assert bank["main_in"] == pytest.approx(4_000_000)
    assert bank["flow_direction"] == "inflow"
    assert (out_dir / "stockdb_moneyflow_raw_20261119.json").is_file()
    assert (out_dir / "stockdb_moneyflow_20261119.json").is_file()
    assert (out_dir / "stockdb_tdx_concept_20261119.json").is_file()
    assert (out_dir / "stockdb_tdx_industry_20261119.json").is_file()
    assert (out_dir / "stockdb_tdx_concept_narrow_20261119.json").is_file()
    evidence_path = out_dir / "stockdb_hotspot_evidence_20261119.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["status"] == "unavailable"
    assert evidence["ranking_integration"] == "disabled"
    assert evidence["legacy_top20_used"] is False
