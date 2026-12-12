"""P0：关系与成分有效期 / AI 审核闸。"""
from __future__ import annotations

import pytest

from quant.theme.master.theme_master import ThemeMasterStore
from quant.theme.master.theme_membership import ThemeMembershipStore
from quant.theme.master.theme_relation import ThemeRelationStore


def test_parent_relation_and_list(tmp_path):
    db = tmp_path / "tm.sqlite"
    master = ThemeMasterStore(db)
    a = master.upsert_theme("人工智能", theme_level="L1")
    b = master.upsert_theme("算力", theme_level="L2", parent_theme_id=a["theme_id"])
    rel = ThemeRelationStore(db)
    row = rel.add(
        a["theme_id"],
        b["theme_id"],
        "PARENT_OF",
        asof="2026-12-04",
        evidence="产业层级",
    )
    assert row["relation_type"] == "PARENT_OF"
    assert row["valid_from"] == "2026-12-04"
    assert row["known_from"] == "2026-12-04"
    listed = rel.list_for(a["theme_id"])
    assert any(x["relation_id"] == row["relation_id"] for x in listed)


def test_ai_candidate_cannot_direct_approve(tmp_path):
    db = tmp_path / "tm.sqlite"
    master = ThemeMasterStore(db)
    t = master.upsert_theme("液冷")
    mem = ThemeMembershipStore(db)
    with pytest.raises(PermissionError):
        mem.add(
            t["theme_id"],
            "300750",
            "AI_CANDIDATE",
            review_status="APPROVED",
        )
    row = mem.add(
        t["theme_id"],
        "300750",
        "AI_CANDIDATE",
        review_status="DRAFT",
        asof="2026-12-01",
    )
    assert row["review_status"] == "DRAFT"
    with pytest.raises(PermissionError):
        mem.set_review_status(row["relation_id"], "APPROVED")
