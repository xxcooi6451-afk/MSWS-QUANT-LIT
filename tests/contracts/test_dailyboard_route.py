"""Daily research board HTTP freshness contracts."""

from __future__ import annotations

from urllib.parse import urlparse

from deploy.http_get_routes import GetRouteMixin


class _Handler(GetRouteMixin):
    def __init__(self):
        self.body = None
        self.code = None

    def _runtime(self):
        return None

    def _json(self, payload, code=200):
        self.body = payload
        self.code = code


def _board_helpers(monkeypatch, board):
    monkeypatch.setattr(
        "quant.analysis.research_daily.resolve_board_asof",
        lambda asof: asof or "2026-12-03",
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.ladder_asof_ymd",
        lambda: "2026-12-03",
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.load_daily_board",
        lambda _asof: board,
    )


def test_dailyboard_stale_cache_exposes_rerun_target(monkeypatch):
    _board_helpers(
        monkeypatch,
        {"ok": True, "asof": "2026-12-01", "items": [{"symbol": "600001"}]},
    )

    handler = _Handler()
    handler._handle_research_dailyboard(urlparse(""))

    assert handler.code == 200
    assert handler.body["ok"] is True
    assert handler.body["cached"] is True
    assert handler.body["stale"] is True
    assert handler.body["ladder_asof"] == "2026-12-03"
    assert handler.body["target_asof"] == "2026-12-03"


def test_dailyboard_explicit_history_keeps_requested_asof(monkeypatch):
    _board_helpers(
        monkeypatch,
        {"ok": True, "asof": "2026-12-01", "items": [{"symbol": "600001"}]},
    )

    handler = _Handler()
    handler._handle_research_dailyboard(urlparse("?asof=2026-12-01"))

    assert handler.body["stale"] is True
    assert handler.body["ladder_asof"] == "2026-12-03"
    assert "target_asof" not in handler.body


def test_dailyboard_missing_has_explicit_ladder_context(monkeypatch):
    _board_helpers(monkeypatch, None)

    handler = _Handler()
    handler._handle_research_dailyboard(urlparse(""))

    assert handler.body == {
        "ok": False,
        "missing": True,
        "asof": "",
        "ladder_asof": "2026-12-03",
        "stale": True,
        "message": "当日评分板尚未生成",
    }
