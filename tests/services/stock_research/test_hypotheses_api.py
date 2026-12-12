"""GET /api/research/hypotheses 契约（不启 HTTP，测 list + 路由登记）。"""
from __future__ import annotations

from quant.services.stock_research.stock_hypothesis import (
    append_hypothesis_version,
    draft_stock_hypothesis,
    list_hypotheses,
)


def test_list_hypotheses_after_append(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "quant.services.stock_research.stock_hypothesis._store_dir",
        lambda: tmp_path,
    )
    hyp = draft_stock_hypothesis(
        "600519",
        thesis="站上均线",
        invalidation="跌破MA20",
        snapshot={"current": 11.0, "ma20": 10.0},
    )
    stored = append_hypothesis_version(hyp)
    assert stored.get("stored") is True
    items = list_hypotheses("600519", limit=5)
    assert items
    assert items[0]["symbol"] == "600519"
    assert items[0]["hypothesis_id"] == stored["hypothesis_id"]


def test_research_hypotheses_route_registered():
    from deploy.http_sector_route_helpers import _ROUTES

    assert _ROUTES.get("/api/research/hypotheses") == "_handle_research_hypotheses"
    from deploy.http_get_routes import GetRouteMixin

    assert hasattr(GetRouteMixin, "_handle_research_hypotheses")
