"""P0：run 不覆盖 + 缺资金 WARN。"""
from __future__ import annotations

from quant.theme.adapters.legacy_adapter import enrich_radar_payload
from quant.theme.master.data_quality import assess_theme_data_quality
from quant.theme.master.theme_master import ThemeMasterStore
from quant.theme.runs.theme_run import ThemeRunStore


def test_missing_fund_is_warn_not_zero():
    q = assess_theme_data_quality(
        asof="2026-12-04",
        ladder_asof="2026-12-04",
        fund_ready=False,
    )
    assert q["status"] == "WARN"
    assert "fund_snapshot" in q["missing_fields"]
    assert q["confidence"] < 0.9


def test_run_ids_unique_same_asof(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    store = ThemeRunStore(db)
    a = store.start("2026-12-04", quality={"status": "PASS"})
    b = store.start("2026-12-04", quality={"status": "PASS"})
    assert a["run_id"] != b["run_id"]
    store.finish(a["run_id"], status="SUCCESS")
    store.finish(b["run_id"], status="SUCCESS")
    listed = store.list_runs(limit=10)
    ids = {r["run_id"] for r in listed}
    assert a["run_id"] in ids and b["run_id"] in ids


def test_enrich_radar_adds_theme_id(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    st = ThemeMasterStore(db)
    radar = {
        "asof": "2026-12-04",
        "fund_ready": False,
        "themes": [
            {"label": "算力", "score": 80},
            {"label": "液冷", "score": 70},
        ],
    }
    out = enrich_radar_payload(radar, store=st, fund_ready=False)
    assert out["themes"][0]["theme_id"].startswith("THM_")
    assert out["themes"][1]["theme_id"].startswith("THM_")
    assert out["quality"]["status"] == "WARN"
    assert out["v2_enrichment"] == "theme_id_only"
    # 原分数未改
    assert out["themes"][0]["score"] == 80
