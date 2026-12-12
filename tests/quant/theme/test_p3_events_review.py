"""P3：事件树证据层 / AI 审核 / 监控。"""
from __future__ import annotations

from quant.theme.events.theme_event import enrich_event_tree_v2
from quant.theme.master.theme_master import ThemeMasterStore
from quant.theme.master.theme_membership import ThemeMembershipStore
from quant.theme.review.ai_theme_review import (
    promote_ai_relation,
    reject_ai_relation,
    review_checklist,
    submit_ai_candidate,
)
from quant.theme.services.monitor import build_monitor_snapshot
from quant.theme.runs.theme_run import ThemeRunStore


def test_event_tree_v2_theme_id_and_facts(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    ThemeMasterStore(db).seed_from_alias_json()
    stocks = [
        {
            "code": "600519",
            "name": "A",
            "lbts": 3,
            "theme": "算力",
            "reason": "算力+光模块",
        },
        {
            "code": "000001",
            "name": "B",
            "lbts": 2,
            "theme": "算力",
            "reason": "算力",
        },
    ]
    out = enrich_event_tree_v2(stocks, asof="2026-12-04", store=ThemeMasterStore(db))
    assert out["ok"] is True
    assert out["node_count"] >= 1
    node = out["nodes"][0]
    assert node.get("facts")
    assert node.get("evidence")
    assert any(f["fact_type"] == "LIMIT_UP" for f in node["facts"])


def test_ai_review_promote_and_reject(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    master = ThemeMasterStore(db)
    master.seed_from_alias_json()
    themes = master.list_themes(limit=1)
    tid = themes[0]["theme_id"]
    store = ThemeMembershipStore(db)

    row = submit_ai_candidate(
        store,
        theme_id=tid,
        stock_code="600519",
        evidence_text="AI dig catalyst",
        evidence_source="ai_mine",
    )
    assert row["relation_type"] == "AI_CANDIDATE"
    assert row["review_status"] == "PENDING_REVIEW"
    cl = review_checklist(row)
    assert cl["ok"] is True

    # 禁止直接 set APPROVED
    try:
        store.set_review_status(row["relation_id"], "APPROVED")
        assert False, "should raise"
    except PermissionError:
        pass

    promoted = promote_ai_relation(
        store,
        row["relation_id"],
        new_relation_type="MARKET_CONCEPT",
        reviewer="tester",
        note="人工确认",
    )
    assert promoted["relation_type"] == "MARKET_CONCEPT"
    assert promoted["review_status"] == "APPROVED"

    row2 = submit_ai_candidate(
        store,
        theme_id=tid,
        stock_code="000001",
        evidence_text="weak",
        evidence_source="ai_mine",
    )
    rejected = reject_ai_relation(
        store, row2["relation_id"], reviewer="tester", note="证据不足"
    )
    assert rejected["review_status"] == "REJECTED"

    pending = store.list_pending(limit=50)
    assert all(p["review_status"] in ("DRAFT", "PENDING_REVIEW") for p in pending)


def test_monitor_snapshot(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    runs = ThemeRunStore(db)
    r = runs.start("2026-12-04", manifest={"pipeline": "p3_verify"})
    runs.finish(r["run_id"], status="SUCCESS", manifest={"pipeline": "p3_verify"})
    snap = build_monitor_snapshot(limit=10)
    assert snap["n_runs"] >= 1
    assert snap["health"] in ("OK", "WARN", "DEGRADED")
    assert "by_pipeline" in snap
