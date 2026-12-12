"""通达信所属概念三级（细/中/宽/行业）与批量挂载。"""

from __future__ import annotations

from quant.analysis.lianban_pipeline_v2 import build_pipeline_theme_overlap
from quant.analysis.tdx_concept_levels import (
    attach_tdx_concepts_to_stocks,
    batch_concepts_for_codes,
    concept_level,
    normalize_concept_row,
)


def test_concept_level_by_member_count():
    assert concept_level("HY", 25) == "行业"
    assert concept_level("GN", 125) == "细概念"
    assert concept_level("GN", 340) == "中概念"
    assert concept_level("GN", 941) == "宽概念"


def test_normalize_and_attach_huadong_like():
    raw = [
        {"name": "工业母机", "kind": "GN", "member_count": 125, "concept_id": "GN:工业母机"},
        {"name": "芯片", "kind": "GN", "member_count": 941, "concept_id": "GN:芯片"},
        {"name": "T070401", "kind": "HY", "member_count": 25, "concept_id": "HY:T070401"},
    ]
    norms = [normalize_concept_row(r) for r in raw]
    assert norms[0]["level"] == "细概念"
    assert norms[1]["level"] == "宽概念"
    assert norms[2]["level"] == "行业"
    stocks = attach_tdx_concepts_to_stocks(
        [{"code": "002248", "name": "华东数控", "theme": "专用设备", "score": 55}],
        {"002248": norms},
    )
    assert stocks[0]["tdx_fine_names"] == ["工业母机"]
    assert "芯片" in stocks[0]["tdx_concept_names"]
    assert "T070401" in stocks[0]["tdx_hy_names"]


def test_overlap_prefers_tdx_concepts_over_ladder_theme():
    stocks = [
        {
            "code": "1",
            "name": "甲",
            "theme": "杂讯",
            "score": 55,
            "priority": "P0",
            "lbts": 2,
            "_overlap_pool": "一进二",
            "tdx_concepts": [
                {"name": "工业母机", "kind": "GN", "level": "细概念", "member_count": 125},
                {"name": "东数西算", "kind": "GN", "level": "中概念", "member_count": 300},
                {"name": "芯片", "kind": "GN", "level": "宽概念", "member_count": 900},
            ],
            "tdx_concept_names": ["工业母机", "东数西算", "芯片"],
            "tdx_fine_names": ["工业母机"],
        },
        {
            "code": "2",
            "name": "乙",
            "theme": "杂讯2",
            "score": 50,
            "priority": "P1",
            "lbts": 1,
            "_overlap_pool": "二进三",
            "tdx_concepts": [
                {"name": "工业母机", "kind": "GN", "level": "细概念", "member_count": 125},
                {"name": "东数西算", "kind": "GN", "level": "中概念", "member_count": 300},
            ],
            "tdx_concept_names": ["工业母机", "东数西算"],
            "tdx_fine_names": ["工业母机"],
        },
    ]
    out = build_pipeline_theme_overlap(stocks, min_overlap=2)
    # 主表只统计中级概念
    assert out["level_filter"] == "中概念"
    assert out["tags"][0]["theme"] == "东数西算"
    assert out["tags"][0]["concept_level"] == "中概念"
    assert all(t.get("concept_level") == "中概念" for t in out["themes"])
    assert out["stock_rank"][0]["overlap_hit_n"] >= 1
    roles = out["concept_role_rows"]
    assert roles
    assert set(roles[0]) >= {
        "seq", "fine_concept", "code", "name", "mid_role", "fine_role",
    }
    by_code = {r["code"]: r for r in roles}
    assert by_code["1"]["fine_concept"] == "工业母机"
    assert by_code["1"]["fine_role"] == "龙头"
    assert by_code["2"]["fine_role"] in ("中军", "其他")
    assert by_code["1"]["mid_role"] == "龙头"


def test_batch_concepts_for_codes_empty_without_store():
    assert batch_concepts_for_codes(None, ["002248"]) == {}
