"""C3 股本市值口径 + C4 警告追加 / SOURCE_DOWN。"""
from __future__ import annotations

from pathlib import Path

from quant.valuation import data_loader
from quant.valuation.data_quality import append_warnings, merge_warning_lists
from quant.valuation.models import run_pb
from quant.valuation.risks import hard_stops_block_compute


def test_market_caps_split_when_float_ne_total(monkeypatch):
    monkeypatch.setattr(
        data_loader,
        "load_close_and_name",
        lambda *_a, **_k: {"close": 10.0, "name": "X", "trade_date": "2026-01-01"},
    )
    # float 0.8 万股 → 8000；total 1.0 万股 → 10000
    monkeypatch.setattr(
        data_loader,
        "load_shares_maps",
        lambda: ({"600000": 0.8}, {"600000": 1.0}),
    )
    monkeypatch.setattr(
        data_loader,
        "_load_rows",
        lambda *_a, **_k: (
            [{"报告期": "2025-12-31", "基本每股收益": 1.0, "每股净资产": 5.0}],
            "test",
        ),
    )
    monkeypatch.setattr(data_loader, "_cache_path", lambda _c: Path("c.json"))

    result = data_loader.load_valuation_inputs(
        "600000", data_cutoff_date="2026-01-01"
    )
    assert result["total_shares"] == 10_000.0
    assert result["float_shares"] == 8_000.0
    assert result["market_cap_total"] == 100_000.0
    assert result["market_cap_float"] == 80_000.0
    assert result["shares_basis"] == "total"
    assert result["weighted_avg_shares"] is None
    assert result["diluted_shares"] is None


def test_pb_uses_total_shares_not_float():
    pb = run_pb(
        {
            "bps": 10.0,
            "total_shares": 100.0,
            "float_shares": 50.0,
            "shares": 100.0,
        },
        "稳定成熟型",
        {"stable_base": 2.0},
    )
    assert pb["status"] == "PASS"
    assert pb["shares_basis"] == "total"
    assert pb["shares_used"] == 100.0
    assert pb["net_assets"] == 1000.0
    assert "流通股本" in pb["note"]


def test_append_warnings_never_wiped_by_empty():
    dq = {"status": "WARN", "warnings": ["缺总股本"]}
    # 误用空列表不应抹掉 —— append_warnings 只追加
    out = append_warnings(dq, None, "", "新警告")
    assert "缺总股本" in out["warnings"]
    assert "新警告" in out["warnings"]
    # 再次「空追加」保持原样
    out2 = append_warnings(out)
    assert out2["warnings"] == out["warnings"]
    merged = merge_warning_lists(["A"], [], ["B"], ["A"])
    assert merged == ["A", "B"]


def test_source_down_forces_hold_and_hard_stop():
    status, stops = data_loader._determine_valuation_status(
        "source_down",
        {},
        {},
        None,
        [],
    )
    assert status == "HOLD"
    assert "SOURCE_DOWN" in stops
    assert hard_stops_block_compute(stops) is True
