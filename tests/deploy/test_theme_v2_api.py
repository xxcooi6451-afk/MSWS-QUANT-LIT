"""P0：V2 API 契约 + Legacy radar 冒烟（不启真实服务时测 handler 逻辑）。"""
from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import urlparse

from quant.theme.adapters.legacy_adapter import v2_envelope
from quant.theme.master.theme_master import ThemeMasterStore


class _FakeHandler:
    def __init__(self):
        self.last = None
        self.status = None

    def _json(self, payload, status=200):
        self.last = payload
        self.status = status


def test_v2_envelope_shape():
    env = v2_envelope({"x": 1}, asof="2026-12-04", run_id="TR-1")
    assert env["ok"] is True
    assert env["version"] == "2.0"
    assert env["data"]["x"] == 1
    assert "quality" in env
    assert "rule_version" in env


def test_v2_master_list_seeds(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    from deploy.http_theme_v2_routes import handle_theme_v2_get

    h = _FakeHandler()
    url = urlparse("/api/theme/v2/master?limit=50")
    ok = handle_theme_v2_get(h, SimpleNamespace(), "/api/theme/v2/master", url)
    assert ok is True
    assert h.status == 200
    assert h.last["ok"] is True
    assert h.last["data"]["n"] >= 1
    # DB 已有种子
    assert ThemeMasterStore(db).list_themes(limit=10)


def test_v2_market_and_mainlines_p1(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))

    class _Radar:
        def get_theme_radar(self, top_n=5, date=None):
            return {
                "asof": "2026-12-03",
                "fund_ready": True,
                "zt_count": 60,
                "max_lbts": 5,
                "themes": [
                    {
                        "label": "算力",
                        "score": 70,
                        "zt_count": 4,
                        "max_lbts": 3,
                        "streak": 3,
                        "max_streak": 4,
                        "rank": 2,
                        "net_inflow": 1e8,
                    }
                ],
            }

        def get_theme_persistence(self, date=None, n=30, top_n=30):
            return {
                "themes": [
                    {
                        "label": "算力",
                        "streak": 3,
                        "max_streak": 4,
                        "rank": 2,
                    }
                ]
            }

    from deploy.http_theme_v2_routes import handle_theme_v2_get

    h = _FakeHandler()
    app = SimpleNamespace(theme_radar=_Radar())
    ok = handle_theme_v2_get(
        h, app, "/api/theme/v2/market", urlparse("/api/theme/v2/market")
    )
    assert ok is True
    market = (h.last["data"] or {}).get("market") or {}
    assert market.get("market_state") in (
        "CHAOTIC",
        "IGNITION",
        "EXPANSION",
        "OVERHEATED",
        "RETREAT",
    )
    assert h.last["run_id"]
    assert h.last["asof"] == "2026-12-03"

    h2 = _FakeHandler()
    ok2 = handle_theme_v2_get(
        h2, app, "/api/theme/v2/mainlines", urlparse("/api/theme/v2/mainlines")
    )
    assert ok2 is True
    rows = (h2.last["data"] or {}).get("mainlines") or []
    assert rows
    assert rows[0].get("mainline_level")
    assert rows[0].get("theme_id")


def test_v2_p2_structure_candidates_risks(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))

    class _Radar:
        def get_theme_radar(self, top_n=5, date=None):
            return {
                "asof": "2026-12-03",
                "fund_ready": True,
                "zt_count": 40,
                "max_lbts": 3,
                "themes": [
                    {
                        "label": "算力",
                        "score": 70,
                        "zt_count": 4,
                        "max_lbts": 3,
                        "streak": 3,
                        "stocks": [
                            {
                                "code": "600519",
                                "name": "A",
                                "lbts": 3,
                                "amount_wan": 90000,
                                "turnover_pct": 11,
                                "pct_chg": 10,
                                "first_limit_rank": 1,
                            },
                            {
                                "code": "000001",
                                "name": "B",
                                "lbts": 1,
                                "amount_wan": 110000,
                                "turnover_pct": 7,
                                "pct_chg": 5,
                                "ma_align": True,
                                "rs": 72,
                                "drawdown": 0.08,
                            },
                            {
                                "code": "300001",
                                "name": "C",
                                "lbts": 0,
                                "days_from_low": 2,
                                "pct_chg": 8,
                                "turnover_pct": 10,
                                "platform_break": True,
                                "amount_wan": 15000,
                            },
                        ],
                    }
                ],
            }

        def get_theme_persistence(self, date=None, n=30, top_n=30):
            return {"themes": [{"label": "算力", "streak": 3, "rank": 1}]}

    from deploy.http_theme_v2_routes import handle_theme_v2_get

    h = _FakeHandler()
    app = SimpleNamespace(theme_radar=_Radar())
    ok = handle_theme_v2_get(
        h,
        app,
        "/api/theme/v2/candidates",
        urlparse("/api/theme/v2/candidates"),
    )
    assert ok is True
    cands = (h.last["data"] or {}).get("candidates") or []
    assert cands
    assert all(c.get("candidate_channel") for c in cands)

    # structure by name
    h2 = _FakeHandler()
    ok2 = handle_theme_v2_get(
        h2,
        app,
        "/api/theme/v2/structure/%E7%AE%97%E5%8A%9B",
        urlparse("/api/theme/v2/structure/%E7%AE%97%E5%8A%9B"),
    )
    # path may arrive decoded by server; call with plain 算力
    if not ok2 or h2.status == 404:
        h2 = _FakeHandler()
        ok2 = handle_theme_v2_get(
            h2,
            app,
            "/api/theme/v2/structure/算力",
            urlparse("/api/theme/v2/structure/算力"),
        )
    assert ok2 is True
    assert (h2.last["data"] or {}).get("structure_state") or (
        h2.last["data"] or {}
    ).get("roles")

    h3 = _FakeHandler()
    ok3 = handle_theme_v2_get(
        h3, app, "/api/theme/v2/risks", urlparse("/api/theme/v2/risks")
    )
    assert ok3 is True
    assert "risk" in (h3.last["data"] or {})


def test_v2_verification_post_and_list(tmp_path, monkeypatch):
    db = tmp_path / "tm.sqlite"
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(db))
    from deploy.http_theme_v2_routes import handle_theme_v2_get, handle_theme_v2_post

    h = _FakeHandler()
    ok = handle_theme_v2_post(
        h,
        SimpleNamespace(),
        "/api/theme/v2/verification/run",
        {
            "asof": "2026-12-01",
            "theme": {
                "theme_id": "THM_T",
                "theme_name": "算力",
                "daily_heat_score": 60,
                "persistence_score": 55,
                "zt_count": 3,
                "mainline": {"mainline_level": "CANDIDATE"},
            },
            "future_themes": [
                {"daily_heat_score": 58, "persistence_score": 54, "zt_count": 3},
                {"daily_heat_score": 50, "persistence_score": 50, "zt_count": 2},
                {"daily_heat_score": 40, "persistence_score": 40, "zt_count": 1},
                {"daily_heat_score": 30, "persistence_score": 30, "zt_count": 0},
            ],
            "record": True,
        },
    )
    assert ok is True
    assert h.last["ok"] is True
    assert h.last["data"]["verification"]["n_done"] > 0
    rid = h.last.get("run_id")
    assert rid

    h2 = _FakeHandler()
    ok2 = handle_theme_v2_get(
        h2,
        SimpleNamespace(),
        "/api/theme/v2/verification",
        urlparse("/api/theme/v2/verification?limit=10"),
    )
    assert ok2 is True
    assert (h2.last["data"] or {}).get("n", 0) >= 1

    h3 = _FakeHandler()
    ok3 = handle_theme_v2_get(
        h3,
        SimpleNamespace(),
        f"/api/theme/v2/verification/{rid}",
        urlparse(f"/api/theme/v2/verification/{rid}"),
    )
    assert ok3 is True
    assert (h3.last["data"] or {}).get("run", {}).get("run_id") == rid


def test_legacy_radar_path_still_registered():
    from deploy import http_metadata as meta

    paths = {
        x["path"]
        for x in meta.API_REGISTRY
        if x.get("group") in ("题材", "题材V2")
    }
    assert "/api/theme/radar" in paths
    assert "/api/theme/v2/master" in paths
    assert "/api/theme/v2/master/coverage" in paths
    assert "/api/theme/v2/master/aliases" in paths
    assert "/api/theme/v2/candidates" in paths
    assert "/api/theme/v2/structure/{theme_id}" in paths
    assert "/api/theme/v2/verification" in paths
    assert "/api/theme/v2/verification/run" in paths
    assert "/api/theme/v2/verification/sample-report" in paths
    assert "/api/theme/v2/events" in paths
    assert "/api/theme/v2/events/verify" in paths
    assert "/api/theme/v2/reviews" in paths
    assert "/api/theme/v2/monitor" in paths
    assert "/api/theme/v2/monitor/alert" in paths
    assert "/api/theme/v2/monitor/alert/config" in paths
    assert "/api/theme/v2/master/coverage" in paths
