"""概练题材只读挂接 StockDB 概念资金方向。"""
from __future__ import annotations

import json

from quant.analysis.theme_fund_direction import (
    attach_fund_direction,
    enrich_zt_reason_labels,
    extract_zt_reason_labels,
    identity_main_in_out_ok,
    load_concept_fund_index,
)


def _write_concept(tmp_path, d8="20261119", *, narrow=False):
    name = (
        f"stockdb_tdx_concept_narrow_{d8}.json"
        if narrow
        else f"stockdb_tdx_concept_{d8}.json"
    )
    path = tmp_path / name
    payload = {
        "trade_date": "2026-11-19",
        "layer": "L2_narrow" if narrow else "L2",
        "ranking_integration": "disabled",
        "research_only": True,
        "membership_condition": "conditional_current_membership",
        "meta": {
            "membership_mode": "current",
            "direction_schema_version": "fund_direction_v1",
            "multi_membership_overlap": True,
            "kind": "GN",
        },
        "items": [
            {
                "concept_id": "GN:机器人",
                "name": "机器人",
                "member_count": 80,
                "covered_members": 70,
                "coverage_rate": 0.875,
                "main_in": 1_000_000,
                "main_out": 400_000,
                "main_force_inflow": 600_000,
                "net_inflow": 600_000,
                "flow_bias": 0.214286,
                "flow_direction": "inflow",
                "in_out_intensity": 1_400_000,
                "layer": "L2",
                "source": "stockdb_moneyflow+tdx_GN",
            },
            {
                "concept_id": "GN:银行",
                "name": "银行",
                "member_count": 40,
                "covered_members": 40,
                "coverage_rate": 1.0,
                "main_in": 100_000,
                "main_out": 500_000,
                "main_force_inflow": -400_000,
                "net_inflow": -400_000,
                "flow_direction": "outflow",
                "layer": "L2",
                "source": "stockdb_moneyflow+tdx_GN",
            },
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_attach_preserves_label_and_marks_miss(tmp_path):
    _write_concept(tmp_path)
    themes = [{"label": "机器人", "max_streak": 3}, {"label": "未知题材"}]
    out, meta = attach_fund_direction(themes, trade_date="20261119", fund_dir=tmp_path)

    assert out[0]["label"] == "机器人"
    assert out[0]["fund_hit"] is True
    assert out[0]["fund_direction"]["flow_direction"] == "inflow"
    assert out[0]["fund_direction"]["source"] == "stockdb_tdx"
    assert out[0]["fund_direction"]["ranking_integration"] == "disabled"
    assert out[1]["fund_hit"] is False
    assert out[1]["fund_direction"]["fund_hit"] is False
    assert meta["fund_hit_n"] == 1
    assert meta["ranking_integration"] == "disabled"


def test_prefer_narrow_and_zt_reason_enrich(tmp_path):
    _write_concept(tmp_path)
    _write_concept(tmp_path, narrow=True)
    # 窄文件改成只有银行，验证 prefer_narrow
    narrow = tmp_path / "stockdb_tdx_concept_narrow_20261119.json"
    payload = json.loads(narrow.read_text(encoding="utf-8"))
    payload["items"] = [payload["items"][1]]
    narrow.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    index, meta = load_concept_fund_index(
        "20261119", fund_dir=tmp_path, prefer_narrow=True
    )
    assert "银行" in index
    assert "机器人" not in index
    assert meta["available"] is True

    labels = extract_zt_reason_labels([
        {"theme": "银行+机器人"},
        {"reason": "银行"},
    ])
    assert labels[0] == "银行"
    enriched, emeta = enrich_zt_reason_labels(
        labels, trade_date="20261119", fund_dir=tmp_path
    )
    assert enriched[0]["fund_hit"] is True
    assert emeta["fund_hit_n"] >= 1


def test_identity_main_in_out():
    assert identity_main_in_out_ok({
        "main_in": 1000, "main_out": 400, "net_inflow": 600,
    }) is True
    assert identity_main_in_out_ok({
        "main_in": 1000, "main_out": 400, "net_inflow": 900,
    }) is False
    assert identity_main_in_out_ok({"main_in": 1}) is None
