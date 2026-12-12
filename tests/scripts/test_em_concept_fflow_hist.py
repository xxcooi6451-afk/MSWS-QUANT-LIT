"""东财概念资金日线解析单测（不联网）。"""
from __future__ import annotations

import json

from scripts.em_concept_fflow_hist import (
    _merge_items,
    backfill,
    parse_fflow_klines,
)


def test_parse_fflow_klines_matches_snapshot_order():
    # 与 concept_20261119 BK1121 字段对齐
    line = (
        "2026-11-19,181126216.0,-259234880.0,78108656.0,110328224.0,70797992.0,"
        "5.73,-8.19,2.47,3.49,2.24,1827.21,1.18,0.00,0.00"
    )
    by = parse_fflow_klines([line], code="BK1121", name="第四代半导体")
    row = by["2026-11-19"]
    assert abs(row["net_inflow"] - 181126216.0) < 1
    assert abs(row["small_inflow"] - (-259234880.0)) < 1
    assert abs(row["mid_inflow"] - 78108656.0) < 1
    assert abs(row["big_inflow"] - 110328224.0) < 1
    assert abs(row["super_inflow"] - 70797992.0) < 1
    assert abs(row["pct"] - 1.18) < 1e-6
    assert row["source"] == "em_fflow_hist"


def test_merge_items_upserts_by_code():
    existing = [
        {"code": "BK0001", "name": "旧板", "net_inflow": 1.0},
        {"code": "BK1785", "name": "福建自贸区", "net_inflow": 2.0},
    ]
    incoming = [
        {"code": "BK1785", "name": "福建自贸区", "net_inflow": 9.0, "mid_inflow": 3.0},
        {"code": "BK9999", "name": "新板", "net_inflow": 5.0},
    ]
    items, upserted = _merge_items(existing, incoming)
    assert upserted == 2
    by = {it["code"]: it for it in items}
    assert by["BK1785"]["net_inflow"] == 9.0
    assert by["BK1785"]["mid_inflow"] == 3.0
    assert by["BK0001"]["net_inflow"] == 1.0
    assert "BK9999" in by
    # 按净流入降序
    assert items[0]["code"] == "BK1785"


def test_backfill_writes_and_merges_without_network(tmp_path, monkeypatch):
    sectors = tmp_path / "sectors"
    sectors.mkdir()
    (sectors / "concept_20261118.json").write_text(
        json.dumps({
            "items": [{"code": "BK1121", "name": "第四代半导体"}],
        }),
        encoding="utf-8",
    )
    line = (
        "2026-11-19,181126216.0,-259234880.0,78108656.0,110328224.0,"
        "70797992.0,5.73,-8.19,2.47,3.49,2.24,1827.21,1.18,0.00,0.00"
    )
    monkeypatch.setattr(
        "scripts.em_concept_fflow_hist.fetch_board_fflow",
        lambda _code: [line],
    )

    created = backfill(
        start="2026-11-19",
        end="2026-11-19",
        sectors_dir=sectors,
        workers=1,
        sleep_s=0,
    )
    assert created["dates_written"] == ["2026-11-19"]

    output = sectors / "concept_20261119.json"
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["items"][0]["net_inflow"] == 181126216.0
    payload["review_note"] = "preserve-me"
    payload["items"].append({
        "code": "BK0001", "name": "旧板", "net_inflow": 1.0,
    })
    output.write_text(json.dumps(payload), encoding="utf-8")

    merged = backfill(
        start="2026-11-19",
        end="2026-11-19",
        sectors_dir=sectors,
        workers=1,
        sleep_s=0,
        merge=True,
    )
    assert merged["dates_merged"] == ["2026-11-19"]
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["review_note"] == "preserve-me"
    assert {item["code"] for item in result["items"]} == {"BK0001", "BK1121"}
