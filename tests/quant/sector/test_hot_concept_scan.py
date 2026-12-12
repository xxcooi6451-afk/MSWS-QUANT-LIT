"""最热概念扫描：concept_top 快照 → 涨停家数/连板 → 热度排名。"""
from __future__ import annotations

import json

from quant.sector.hot_concept_scan import scan_hot_concepts
from quant.sector.limit_stats import (
    concept_limit_stats_from_items,
    is_limit_down_by_pct,
    is_limit_up_by_pct,
)


def _write(root, date, items):
    payload = {"trade_date": f"{date[:4]}-{date[4:6]}-{date[6:]}", "items": items}
    path = root / f"concept_top_{date}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _concept(code, name, inflow, stocks):
    return {"code": code, "name": name, "pct": 3.0,
            "net_inflow": inflow, "inflow_ratio": 1.0, "stocks": stocks}


def _stock(code, pct):
    return {"code": code, "name": "", "price": 10.0,
            "pct": pct, "net_inflow": None, "inflow_ratio": None}


class TestPctLimitHelpers:
    def test_main_board_ten_pct_is_limit(self):
        assert is_limit_up_by_pct(10.0, "600000") is True
        assert is_limit_up_by_pct(9.5, "600000") is True
        assert is_limit_up_by_pct(9.4, "600000") is False

    def test_chinext_ten_pct_is_not_limit(self):
        assert is_limit_up_by_pct(10.0, "300750") is False
        assert is_limit_up_by_pct(20.0, "300750") is True

    def test_bse_twenty_pct_is_not_limit(self):
        assert is_limit_up_by_pct(20.0, "830799") is False
        assert is_limit_up_by_pct(30.0, "830799") is True

    def test_st_uses_five_pct(self):
        assert is_limit_up_by_pct(5.0, "600000", is_st=True) is True
        assert is_limit_up_by_pct(9.9, "600000", is_st=False) is True

    def test_limit_down_symmetry(self):
        assert is_limit_down_by_pct(-10.0, "600000") is True
        assert is_limit_down_by_pct(-9.4, "600000") is False
        assert is_limit_down_by_pct(-10.0, "300750") is False

    def test_none_pct_is_not_limit(self):
        assert is_limit_up_by_pct(None, "600000") is False
        assert is_limit_down_by_pct(None, "600000") is False


class TestConceptLimitStatsFromItems:
    def test_counts_by_board_rule(self):
        items = [_concept("BK1", "AI", 1e8, [
            _stock("600000", 10.0),    # 主板涨停
            _stock("300750", 10.0),    # 创业板 10% 不算
            _stock("830799", 30.0),    # 北交所涨停
            _stock("600001", -10.0),   # 主板跌停
        ])]
        stats = concept_limit_stats_from_items(items)
        assert stats["BK1"]["limit_up_count"] == 2
        assert stats["BK1"]["limit_down_count"] == 1
        assert stats["BK1"]["member_count"] == 4

    def test_skips_malformed_rows(self):
        items = [_concept("BK2", "X", 0.0, [_stock("", 10.0), {"code": "600000"}])]
        stats = concept_limit_stats_from_items(items)
        assert stats["BK2"]["limit_up_count"] == 0


class TestScanHotConcepts:
    def test_ranks_by_heat_not_inflow_alone(self, tmp_path):
        _write(tmp_path, "20260105", [
            _concept("MONEY", "避险", 5e8, [_stock("600000", 1.0)]),
            _concept("HOT", "真热点", 1e8, [
                _stock("600001", 10.0), _stock("600002", 10.0),
            ]),
        ])
        result = scan_hot_concepts(tmp_path, lookback_files=3)
        assert result.concepts[0].code == "HOT"
        assert result.concepts[0].limit_up_count == 2
        assert result.trade_date == "2026-01-05"

    def test_streak_across_days(self, tmp_path):
        for date in ("20260105", "20260106", "20260107"):
            _write(tmp_path, date, [
                _concept("BK1", "连板", 1e8, [_stock("600000", 10.0)]),
            ])
        result = scan_hot_concepts(tmp_path, lookback_files=5)
        assert result.concepts[0].max_streak == 3

    def test_uses_latest_non_empty_snapshot(self, tmp_path):
        _write(tmp_path, "20260105", [_concept("OLD", "旧", 1e8, [])])
        _write(tmp_path, "20260106", [])          # 空壳（L3 降级）
        result = scan_hot_concepts(tmp_path, lookback_files=5)
        assert result.trade_date == "2026-01-05"
        assert "concept_top_20260106.json" not in result.scanned_files

    def test_empty_dir_reports_warning(self, tmp_path):
        result = scan_hot_concepts(tmp_path)
        assert result.concepts == []
        assert result.warnings
        assert result.trade_date == ""

    def test_single_snapshot_warns_about_streak(self, tmp_path):
        _write(tmp_path, "20260105", [_concept("BK1", "AI", 1e8, [])])
        result = scan_hot_concepts(tmp_path)
        assert any("连板" in w for w in result.warnings)

    def test_to_dict_shape(self, tmp_path):
        _write(tmp_path, "20260105", [
            _concept("BK1", "AI", 1e8, [_stock("600000", 10.0)]),
        ])
        payload = scan_hot_concepts(tmp_path).to_dict()
        assert set(payload) >= {
            "trade_date", "hot_concepts", "limit_up_total",
            "limit_down_total", "scanned_files", "warnings", "scope_note",
        }
        assert payload["hot_concepts"][0]["code"] == "BK1"
        assert payload["limit_up_total"] == 1
        assert "下界" in payload["scope_note"]
        assert payload["view"] == "legacy_concept_top20_lower_bound"
        assert payload["ranking_integration"] == "disabled"

    def test_missing_fund_is_not_silent_zero(self, tmp_path):
        missing = _concept("MISSING", "缺资金", None, [_stock("600000", 10.0)])
        del missing["net_inflow"]
        _write(tmp_path, "20260105", [
            missing,
            _concept("KNOWN", "有资金", 1e8, [_stock("600001", 1.0)]),
        ])

        result = scan_hot_concepts(tmp_path, as_of="2026-01-05")

        assert [item.code for item in result.concepts] == ["KNOWN"]
        assert result.data_quality["fund_missing_concepts"] == 1
        assert any("资金" in warning for warning in result.warnings)
        assert result.status == "degraded"

    def test_corrupt_snapshot_is_skipped(self, tmp_path):
        _write(tmp_path, "20260105", [_concept("BK1", "AI", 1e8, [])])
        (tmp_path / "concept_top_20260106.json").write_text("{not json",
                                                            encoding="utf-8")
        result = scan_hot_concepts(tmp_path)
        assert result.trade_date == "2026-01-05"


def test_scan_is_deterministic(tmp_path):
    _write(tmp_path, "20260105", [
        _concept("A", "a", 1e8, [_stock("600000", 10.0)]),
        _concept("B", "b", 1e8, [_stock("600000", 10.0)]),
    ])
    first = scan_hot_concepts(tmp_path)
    second = scan_hot_concepts(tmp_path)
    assert [c.code for c in first.concepts] == [c.code for c in second.concepts]


def test_stale_snapshot_is_explicitly_marked(tmp_path):
    _write(tmp_path, "20260105", [
        _concept("BK1", "AI", 1e8, [_stock("600000", 10.0)]),
    ])

    result = scan_hot_concepts(
        tmp_path, as_of="2026-01-10", max_snapshot_age_sessions=1,
    )

    assert result.status == "stale"
    assert result.data_quality["age_sessions"] > 1
    assert any("陈旧" in warning for warning in result.warnings)
    assert result.to_dict()["warning_count"] == len(result.warnings)


def test_fresh_complete_snapshot_has_machine_readable_quality(tmp_path):
    for date in ("20260105", "20260106"):
        path = _write(tmp_path, date, [
            _concept("BK1", "AI", 1e8, [_stock("600000", 10.0)]),
        ])
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source_timestamps"] = {
            "concept_top": f"{payload['trade_date']}T15:30:00"
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    result = scan_hot_concepts(
        tmp_path, as_of="2026-01-06", max_snapshot_age_sessions=1,
    )

    assert result.status == "ok"
    assert result.data_quality["member_coverage"] == 1
    assert result.data_quality["source_timestamps"]["concept_top"]


def test_low_member_coverage_degrades_the_snapshot(tmp_path):
    _write(tmp_path, "20260106", [
        _concept("BK1", "AI", 1e8, [
            _stock("600000", 10.0),
            {"code": "600001", "pct": None},
        ]),
    ])

    result = scan_hot_concepts(
        tmp_path, as_of="2026-01-06", min_member_coverage=0.8,
    )

    assert result.status == "degraded"
    assert result.data_quality["member_coverage"] == 0.5
    assert any("覆盖率" in warning for warning in result.warnings)


def test_empty_snapshot_has_an_empty_quality_status(tmp_path):
    result = scan_hot_concepts(tmp_path, as_of="2026-01-06")

    assert result.status == "empty"
    assert result.to_dict()["warning_count"] == 1
