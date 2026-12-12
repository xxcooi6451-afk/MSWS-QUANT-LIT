"""题材挖掘三级细化 + 重合锁定（零网络）。"""

from __future__ import annotations

from quant.analysis.theme_mine_lock import (
    attach_tiers_and_lock,
    build_theme_tiers,
    lock_theme_overlap,
)


def test_build_theme_tiers_l1_l2_l3():
    tiers = build_theme_tiers(
        tdx_concepts=[
            {"name": "家电", "kind": "HY", "member_count": 80},
            {"name": "智能家居", "kind": "GN", "member_count": 292},
            {"name": "含B股", "kind": "GN", "member_count": 70},
        ],
        ai={
            "primary_themes": [
                {
                    "name": "智能家居",
                    "confidence": 0.9,
                    "catalyst": "以旧换新",
                    "role": "primary",
                }
            ],
            "secondary_themes": [{"name": "家电出海", "confidence": 0.6}],
        },
        on_ladder={"theme": "家电", "lbts": 2},
    )
    assert any(x["name"] == "家电" for x in tiers["l1"])
    assert any(x["name"] == "智能家居" for x in tiers["l2"])
    l3_names = [x["name"] for x in tiers["l3"]]
    assert "智能家居" in l3_names
    assert "家电出海" in l3_names
    home = next(x for x in tiers["l3"] if x["name"] == "智能家居")
    assert home["parent_l2"] == "智能家居"


def test_lock_requires_multi_source_and_ranks_zt_stocks():
    tiers = build_theme_tiers(
        tdx_concepts=[{"name": "智能家居", "kind": "GN", "member_count": 100}],
        ai={"primary_themes": [{"name": "智能家居", "confidence": 0.88}]},
    )
    tree = [
        {
            "label": "智能家居",
            "count": 2,
            "max_lbts": 3,
            "stocks": [
                {"code": "000521", "name": "长虹美菱", "lbts": 2},
                {"code": "000333", "name": "美的集团", "lbts": 3},
            ],
        }
    ]
    lock = lock_theme_overlap(
        tiers,
        tdx_concepts=[{"name": "智能家居", "kind": "GN"}],
        ai={"primary_themes": [{"name": "智能家居", "confidence": 0.88}]},
        tree_nodes=tree,
    )
    assert lock["locked_n"] >= 1
    top = lock["themes"][0]
    assert top["theme"] == "智能家居"
    assert top["locked"] is True
    assert "tdx" in top["sources"] and "ai" in top["sources"] and "market" in top["sources"]
    assert [s["code"] for s in top["stocks"]] == ["000333", "000521"]
    assert lock["tags"][0]["theme"] == "智能家居"


def test_attach_tiers_and_lock_on_mine_payload():
    mine = {
        "code": "000521",
        "tdx_base": [{"name": "智能家居", "kind": "GN", "member_count": 100}],
        "ai": {
            "primary_themes": [{"name": "智能家居", "confidence": 0.9}],
            "secondary_themes": [],
        },
        "on_ladder": {"theme": "智能家居", "lbts": 2},
    }
    out = attach_tiers_and_lock(
        mine,
        tree_nodes=[{
            "label": "智能家居",
            "stocks": [{"code": "000521", "name": "长虹美菱", "lbts": 2}],
        }],
        ladder_rows=[{"code": "000521", "name": "长虹美菱", "lbts": 2, "theme": "智能家居"}],
    )
    assert out["theme_tiers"]["counts"]["l3"] >= 1
    assert out["theme_lock"]["locked_n"] >= 1
