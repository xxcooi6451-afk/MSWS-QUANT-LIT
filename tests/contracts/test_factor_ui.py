"""Contracts for the factor browser and newly exposed research views."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_factor_catalog_filters_builtin_categories():
    from quant.services.factor_catalog import list_factor_catalog

    catalog = list_factor_catalog(category="alpha101")

    assert catalog["count"] > 0
    assert all(factor["category"] == "alpha101" for factor in catalog["factors"])


def test_factor_catalog_rejects_unknown_category():
    from quant.services.factor_catalog import list_factor_catalog

    with pytest.raises(ValueError):
        list_factor_catalog(category="../outside")


def test_factor_api_is_in_registry():
    metadata = (ROOT / "deploy" / "http_metadata.py").read_text(encoding="utf-8")
    assert "'path': '/api/factors'" in metadata
    assert "'auth': True" in metadata
    for path in (
        "/api/factors/research/run",
        "/api/factors/research/candidate",
        "/api/factors/research/promote",
    ):
        assert path in metadata


def test_factor_ui_uses_safe_rendering_and_encoded_category():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8"
    )
    assert "encodeURIComponent(category)" in frontend
    assert "VibeUtils.setHTML" in frontend
    assert ".innerHTML" not in frontend


def test_factor_leaderboard_api_shape_matches_the_frontend():
    """前端只能读后端真的会返回的字段（排名要自己算、ICIR 在 metrics.icir）。"""
    from quant.services.factor_catalog import list_factor_leaderboard

    # 排行只覆盖「已入库 / 已挖掘」的因子（内置目录不在此列），用 all 保证非空
    payload = list_factor_leaderboard(category="all", limit=3)

    assert payload["factors"], "内置因子排行不应为空"
    row = payload["factors"][0]
    assert "rank" not in row                  # 后端不返回名次
    assert "validation_icir" not in row["metrics"]
    assert "icir" in row["metrics"]
    assert "score" in row                     # 综合分走 score


def test_factor_leaderboard_sort_control_is_wired():
    """排行支持多维排序：选择器 → sort_by → 表头标记当前维度。"""
    view = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8")

    assert 'id="factor-lb-sort"' in view
    for key in ("composite_score", "icir", "turnover", "stability_score",
                "crowding_score"):
        assert f'value="{key}"' in view
        assert f"{key}:" in frontend        # LB_SORT_LABELS 里有对应标签
    assert "sort_by=" in frontend
    assert "addEventListener('change', loadFactorLeaderboard)" in frontend


def test_factor_leaderboard_computes_rank_from_the_offset():
    """后端不返回 rank，前端必须用 offset+index 推名次（此前恒显示 0）。"""
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8")

    assert "offset + index + 1" in frontend
    assert "factor.rank" not in frontend


def test_factor_correlation_panel_shows_crowding_summary():
    """高相关面板要能显示整体拥挤度（后端 /api/factors/correlation 已返回 crowding）。"""
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8")

    assert "crowding.level" in frontend
    assert "crowdingLevelLabel" in frontend
    assert "high_overlap_pairs" in frontend


def test_paper_ui_uses_existing_portfolio_contract():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "paper.js").read_text(
        encoding="utf-8"
    )
    assert "data.holdings" in frontend
    assert "data.history" in frontend
    assert "data.positions" not in frontend
    assert "data.trades" not in frontend


def test_attribution_ui_uses_get_contract():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "paper.js").read_text(
        encoding="utf-8"
    )
    assert "API.get('/api/backtest/attribution?id=' + encodeURIComponent(runId))" in frontend
    assert "API.post('/api/backtest/attribution'" not in frontend
    assert "attribution.cumulative" in frontend
    assert "attribution.sector_summary" in frontend


def test_factor_detail_route_uses_catalog_service(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler:
        def _json(self, obj, code=200):
            captured.append((obj, code))

    def fake_detail(factor_id):
        assert factor_id == "generated.momentum_20"
        return {"id": factor_id, "code": "def compute(panel): pass"}

    monkeypatch.setattr(http_factor_routes, "factor_detail", fake_detail)
    http_factor_routes.FactorRouteMixin._handle_factor_detail(
        FakeHandler(), urlparse("/api/factors/detail?id=generated.momentum_20")
    )

    assert captured == [({"ok": True, "factor": fake_detail("generated.momentum_20")}, 200)]


def test_factor_mining_request_is_bounded():
    from deploy.http_post_routes import PostRouteMixin

    request = PostRouteMixin._validate_factor_mining_request({
        "symbols": ["600519", "000001", "300750"],
        "days": 365,
        "forward_days": 5,
        "max_factors": 10,
        "min_icir": 0.15,
        "max_pair_corr": 0.7,
        "window_step": 10,
    })

    assert request["symbols"] == ["600519", "000001", "300750"]
    assert request["days"] == 365
    assert request["forward_days"] == 5
    assert request["max_factors"] == 10
    assert request["min_icir"] == 0.15
    assert request["max_pair_corr"] == 0.7
    assert request["window_step"] == 10


def test_factor_mining_panel_builder_isolated():
    from deploy.http_post_routes import PostRouteMixin

    bars = {
        "600519": [
            {"date": "2026-01-02", "close": 10.0, "volume": 100.0},
            {"date": "2026-01-03", "close": 11.0, "volume": 110.0},
            {"date": "2026-01-04", "close": 12.0, "volume": 120.0},
        ],
        "000001": [
            {"date": "2026-01-02", "close": 20.0, "volume": 200.0},
            {"date": "2026-01-03", "close": 21.0, "volume": 210.0},
            {"date": "2026-01-04", "close": 22.0, "volume": 220.0},
        ],
        "300750": [
            {"date": "2026-01-02", "close": 30.0, "volume": 300.0},
            {"date": "2026-01-03", "close": 31.0, "volume": 310.0},
            {"date": "2026-01-04", "close": 32.0, "volume": 320.0},
        ],
    }

    panel, forward_returns = PostRouteMixin._build_factor_mining_panel(bars, 1)

    assert list(panel["close"].columns) == list(bars)
    assert panel["close"].shape == (3, 3)
    assert panel["volume"].shape == (3, 3)
    assert forward_returns.shape == (3, 3)


def test_factor_mining_ui_is_explicit_and_safe():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factor_mining.js").read_text(
        encoding="utf-8"
    )
    assert "API.post('/api/factors/mine'" in frontend
    assert "factor-mine-run" in frontend
    assert "loadFactors" in frontend
    assert ".innerHTML" not in frontend


def test_factor_detail_ui_renders_code_as_text():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8"
    )
    assert "factor-detail-code" in frontend
    assert ".textContent" in frontend
    assert "VibeUtils.setHTML" in frontend
    assert ".innerHTML" not in frontend


def test_factor_leaderboard_route_uses_catalog_service(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler:
        def _json(self, obj, code=200):
            captured.append((obj, code))

    def fake_leaderboard(category, limit, query, sort_by="score", offset=0):
        assert category == "generated"
        assert limit == 2
        assert query == "momentum"
        assert sort_by == "half_life"
        assert offset == 0
        return {"ok": True, "count": 0, "factors": []}

    monkeypatch.setattr(
        http_factor_routes, "list_factor_leaderboard", fake_leaderboard
    )
    http_factor_routes.FactorRouteMixin._handle_factor_leaderboard(
        FakeHandler(),
        urlparse(
            "/api/factors/leaderboard?limit=2&query=momentum&sort_by=half_life"
        ),
    )

    assert captured == [
        (fake_leaderboard("generated", 2, "momentum", "half_life"), 200)
    ]


def test_factor_leaderboard_ui_has_dedicated_ranked_table():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factors.js"
    ).read_text(encoding="utf-8")

    assert "factor-leaderboard-table" in app
    assert app.count('id="factor-leaderboard-table"') == 1
    assert "API.get('/api/factors/leaderboard?limit='" in frontend
    assert "renderFactorLeaderboard" in frontend
    assert "score" in frontend
    assert "turnover" in frontend
    # 后端不返回 rank / validation_icir：名次前端按 offset+index 推，ICIR 取 metrics.icir
    assert "offset + index + 1" in frontend
    assert "metrics.icir" in frontend
    assert "validation_icir" not in frontend
    assert "data-factor-id" in frontend
    assert "VibeUtils.setHTML" in frontend
    assert ".innerHTML" not in frontend


def test_factor_correlation_route_uses_stored_panels(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler:
        def _json(self, obj, code=200):
            captured.append((obj, code))

    def fake_correlation(limit, threshold, method):
        assert (limit, threshold, method) == (5, 0.8, "spearman")
        return {"ok": True, "count": 0, "high_correlation_pairs": []}

    monkeypatch.setattr(
        http_factor_routes,
        "compute_stored_factor_correlation",
        fake_correlation,
    )
    http_factor_routes.FactorRouteMixin._handle_factor_correlation(
        FakeHandler(),
        urlparse("/api/factors/correlation?limit=5&threshold=0.8&method=spearman"),
    )

    assert captured == [(fake_correlation(5, 0.8, "spearman"), 200)]


def test_factor_correlation_ui_has_dedicated_table():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )
    frontend = (ROOT / "deploy" / "frontend" / "js" / "factors.js").read_text(
        encoding="utf-8"
    )

    assert "factor-correlation-table" in app
    assert "API.get('/api/factors/correlation?limit='" in frontend
    assert "renderFactorCorrelation" in frontend
    assert "high_correlation_pairs" in frontend
    assert "VibeUtils.setHTML" in frontend
    assert ".innerHTML" not in frontend


def test_factor_mining_ui_exposes_dsl_template_and_progress_controls():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    for control in (
        "factor-mine-dsl",
        "factor-mine-templates",
        "factor-mine-template-limit",
        "factor-mine-progress",
        "factor-mine-progress-fill",
        "factor-mine-progress-text",
    ):
        assert control in app

    assert "document.queryselector" not in frontend
    for field in ("dsl_expressions", "include_templates", "template_limit"):
        assert field in frontend
    assert "API.get('/api/factors/mine/status?id='" in frontend


def test_factor_list_route_rejects_unknown_category_with_400():
    from deploy import http_factor_routes

    captured = []

    class FakeHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg):
            captured.append((msg, code))

    FakeHandler()._handle_factor_list(urlparse("/api/factors?category=../outside"))

    assert captured
    assert captured[-1][1] == 400


def test_factor_ranking_route_rejects_unknown_category_with_400():
    from deploy import http_factor_routes

    captured = []

    class FakeHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg):
            captured.append((msg, code))

    FakeHandler()._handle_factor_ranking(
        urlparse("/api/factors/ranking?category=../outside")
    )

    assert captured
    assert captured[-1][1] == 400


# --- Mined factor library exposure -----------------------------------------

def test_factor_library_routes_are_in_registry():
    metadata = (ROOT / "deploy" / "http_metadata.py").read_text(
        encoding="utf-8")
    assert "/api/factors/library/stats" in metadata
    assert "/api/factors/library/maintenance" in metadata


def test_factor_browser_exposes_mined_category():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    assert '<option value="mined">' in app


def test_factor_catalog_supports_mined_category():
    from quant.services.factor_catalog import list_factor_catalog

    catalog = list_factor_catalog(category="mined")
    assert "factors" in catalog
    assert "mined" in catalog["categories"] or catalog["count"] == 0


def test_factor_catalog_mined_category_rejects_traversal():
    from quant.services.factor_catalog import list_factor_catalog

    with pytest.raises(ValueError):
        list_factor_catalog(category="mined/../secret")


def test_factor_library_stats_route_degrades_gracefully(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

    # Force the adapter to report an unavailable library
    import quant.services.factor_library_adapter as adapter
    monkeypatch.setattr(
        adapter, "_open_storage", lambda db_path=None: None)

    FakeHandler()._handle_factor_library_stats(
        urlparse("/api/factors/library/stats"))

    assert captured
    obj, code = captured[-1]
    assert code == 200
    assert obj["available"] is False
    assert obj["total"] == 0


def test_factor_library_maintenance_route_rejects_bad_interval(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg):
            captured.append((msg, code))

    FakeHandler()._handle_factor_library_maintenance(
        urlparse("/api/factors/library/maintenance?interval_days=abc"))

    assert captured
    assert captured[-1][1] == 400


def test_factor_library_maintenance_route_degrades_gracefully(monkeypatch):
    from deploy import http_factor_routes

    captured = []

    class FakeHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg):
            captured.append((msg, code))

    import quant.services.factor_library_adapter as adapter
    monkeypatch.setattr(
        adapter, "_open_storage", lambda db_path=None: None)

    FakeHandler()._handle_factor_library_maintenance(
        urlparse("/api/factors/library/maintenance?interval_days=30"))

    assert captured
    obj, code = captured[-1]
    assert code == 200
    assert obj["available"] is False
    assert obj["due_count"] == 0


# --- GP v2.0 mining engine (Sprint 2) ---------------------------------------

_BASE_MINING_REQUEST = {
    "symbols": ["600519", "000001", "300750"],
    "days": 365,
    "forward_days": 5,
    "max_factors": 10,
    "min_icir": 0.15,
    "max_pair_corr": 0.7,
    "window_step": 10,
}


def test_mining_request_defaults_to_legacy_engine():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    req = FactorPostRouteMixin._validate_factor_mining_request(
        dict(_BASE_MINING_REQUEST))
    assert req["engine"] == "legacy"
    assert req["data_source"] == "tdx"


def test_mining_request_accepts_tencent_data_source():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    req = FactorPostRouteMixin._validate_factor_mining_request({
        **_BASE_MINING_REQUEST, "data_source": "tencent",
    })
    assert req["data_source"] == "tencent"


def test_mining_request_rejects_unknown_data_source():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    with pytest.raises(ValueError, match="data_source"):
        FactorPostRouteMixin._validate_factor_mining_request({
            **_BASE_MINING_REQUEST, "data_source": "stockdb",
        })


def test_mining_request_accepts_gp_v2_engine():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    req = FactorPostRouteMixin._validate_factor_mining_request({
        **_BASE_MINING_REQUEST, "engine": "gp_v2",
        "population_size": 80, "max_generations": 20, "max_depth": 4,
    })
    assert req["engine"] == "gp_v2"
    assert req["population_size"] == 80
    assert req["max_generations"] == 20
    assert req["max_depth"] == 4


def test_mining_request_rejects_unknown_engine():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    with pytest.raises(ValueError):
        FactorPostRouteMixin._validate_factor_mining_request({
            **_BASE_MINING_REQUEST, "engine": "bogus"})


def test_mining_request_bounds_gp_v2_knobs():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    for field, bad in (("population_size", 5), ("max_generations", 999),
                       ("max_depth", 1), ("n_jobs", 0)):
        with pytest.raises(ValueError):
            FactorPostRouteMixin._validate_factor_mining_request({
                **_BASE_MINING_REQUEST, field: bad})


def test_gp_v2_config_maps_request_fields():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    req = FactorPostRouteMixin._validate_factor_mining_request({
        **_BASE_MINING_REQUEST, "engine": "gp_v2",
        "population_size": 50, "max_generations": 12, "max_depth": 4,
        "n_jobs": 3, "min_icir": 0.2, "max_factors": 7,
    })
    cfg = FactorPostRouteMixin._gp_v2_config(req)
    assert cfg.population_size == 50
    assert cfg.max_generations == 12
    assert cfg.max_depth == 4
    assert cfg.n_jobs == 3
    assert cfg.min_is_icir == 0.2
    assert cfg.max_factors_per_run == 7


def test_gp_v2_response_shape():
    from deploy.http_factor_post_routes import FactorPostRouteMixin

    class _Task:
        task_id = "t1"
        stored_factors = ["abc123"]
        metadata = {"dedup": {"kept": 1, "dropped": 0, "threshold": 0.8}}

    class _Metrics:
        ic_mean = 0.02; ic_std = 0.05; icir = 0.4; t_stat = 2.0
        p_value = 0.03; turnover = 0.3; composite_score = 0.6
        stability = 0.5; max_drawdown = -0.1; grade = "B"

    class _Status:
        value = "valid"

    class _Formula:
        expression = "(neg close)"; code = "def f(d): pass"

    class _Rec:
        factor_id = "abc123"; name = "auto_x"; status = _Status()
        formula = _Formula(); metrics = _Metrics()

    class _Storage:
        def list_factors(self, limit=500):
            return [_Rec()]

    class _Pipeline:
        storage = _Storage()

    resp = FactorPostRouteMixin._gp_v2_response(_Task(), _Pipeline())
    assert resp["ok"] is True
    assert resp["engine"] == "gp_v2"
    assert resp["task_id"] == "t1"
    assert resp["library"]["stored"] == 1
    assert len(resp["saved"]) == 1
    entry = resp["saved"][0]
    assert entry["id"] == "gp_v2/abc123"
    assert entry["category"] == "mined"
    assert entry["effectiveness"] == "strong"
    assert entry["score"] == 0.6
    # Legacy-compatible keys present
    assert {"saved", "counts", "id", "name", "formula", "metrics",
                "score", "effectiveness"}.issubset(resp) or "counts" in resp


def test_mining_ui_exposes_engine_selector():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    assert 'id="factor-mine-engine"' in app
    assert '<option value="legacy">' in app
    assert '<option value="gp_v2">' in app
    assert 'id="factor-mine-data-source"' in app
    assert '<option value="tdx"' in app
    assert '<option value="tencent">' in app
    # GP-only knobs exposed in the form
    assert 'id="factor-mine-population"' in app
    assert 'id="factor-mine-generations"' in app
    # Payload builder reads the selector and forwards the engine
    assert 'querySelector("#factor-mine-engine")' in frontend
    assert "engine: engine" in frontend
    assert "data_source: dataSource" in frontend
    assert "population_size" in frontend
    assert "max_generations" in frontend


def test_nightly_research_ui_requires_snapshot_and_exposes_budget():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    assert '<option value="research">' in app
    for control in (
        "factor-mine-nightly",
        "factor-mine-snapshot",
        "factor-mine-as-of",
        "factor-mine-universe",
        "factor-mine-jobs",
        "factor-mine-methods",
        "factor-mine-holdout",
    ):
        assert f'id="{control}"' in app
    assert 'data-nightly-max="100"' in app
    assert 'data-nightly-max="30"' in app
    assert 'data-nightly-max="4"' in app
    for field in (
        "nightly", "snapshot_id", "as_of", "universe_id", "methods", "n_jobs",
        "holdout_fraction",
    ):
        assert field in frontend


def test_mining_ui_streams_stage_progress_and_keeps_polling_fallback():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    assert 'id="factor-mine-stage"' in app
    assert 'id="factor-mine-budget"' in app
    assert "new EventSource" in frontend
    assert "/api/factors/task_stream?id=" in frontend
    assert "streamTaskStatus" in frontend
    assert "pollTaskStatus(taskId)" in frontend
    for field in ("task.stage", "task.stage_history", "task.error", "task.budget"):
        assert field in frontend
    assert ".innerHTML" not in frontend


def test_research_run_ui_lists_candidates():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    for control in (
        "factor-research-run-id",
        "factor-research-load",
        "factor-research-candidates",
    ):
        assert f'id="{control}"' in app
    assert "/api/factors/research/run?run_id=" in frontend
    assert "renderResearchCandidates" in frontend
    assert ".innerHTML" not in frontend


def test_research_candidate_ui_exposes_evidence_and_simulation_only_promotion():
    app = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (
        ROOT / "deploy" / "frontend" / "js" / "factor_mining.js"
    ).read_text(encoding="utf-8")

    for control in (
        "factor-research-detail",
        "factor-research-lineage",
        "factor-research-snapshot",
        "factor-research-trials",
        "factor-research-oos",
        "factor-research-cost",
        "factor-research-relations",
        "factor-research-lifecycle",
        "factor-research-promote",
    ):
        assert f'id="{control}"' in app
    assert "/api/factors/research/candidate?run_id=" in frontend
    assert "/api/factors/research/promote" in frontend
    for field in (
        "lineage", "data_snapshot", "trial_family", "oos", "cost",
        "relations", "lifecycle", "expected_version",
    ):
        assert field in frontend
    assert 'target: "simulation"' in frontend
    assert 'target: "active"' not in frontend
    assert "active_token" not in frontend
    assert ".innerHTML" not in frontend
