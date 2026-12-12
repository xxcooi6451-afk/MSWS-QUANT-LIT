"""契约：GET /api/data/range — 标的可用日期区间探测。"""

from urllib.parse import urlparse

import pytest


def _handler(monkeypatch, coverage=None, raise_exc=None):
    from deploy import http_get_routes

    captured = []

    if coverage is not None or raise_exc is not None:

        def _fake_coverage(_code, *_a, **_k):
            if raise_exc:
                raise raise_exc
            return coverage

        monkeypatch.setattr(
            "quant.data.providers.tdx_local.coverage_range",
            _fake_coverage,
        )

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _runtime(self):
            return None

        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg=""):
            captured.append(({"error": msg}, code))

    return FakeHandler(), captured


def test_data_range_requires_code(monkeypatch):
    h, captured = _handler(monkeypatch)
    assert h._handle_catalog_get("/api/data/range", urlparse("/api/data/range"))
    assert captured[-1][1] == 400
    assert "code" in captured[-1][0]["error"]


def test_data_range_rejects_unknown_source(monkeypatch):
    h, captured = _handler(monkeypatch)
    u = urlparse("/api/data/range?code=sz000001&source=yahoo")
    assert h._handle_catalog_get("/api/data/range", u)
    assert captured[-1][1] == 400
    assert "yahoo" in captured[-1][0]["error"]


def test_data_range_tdx_ok(monkeypatch):
    payload = {
        "ok": True,
        "code": "sz000001",
        "source": "tdx",
        "start": "1991-04-03",
        "end": "2026-11-13",
        "bars": 100,
        "adjust": "none",
    }
    h, captured = _handler(monkeypatch, coverage=payload)
    u = urlparse("/api/data/range?code=sz000001&source=tdx")
    assert h._handle_catalog_get("/api/data/range", u)
    body, code = captured[-1]
    assert code == 200
    assert body["ok"] is True
    assert body["start"] == "1991-04-03"
    assert body["end"] == "2026-11-13"


def test_data_range_stockdb_ok(monkeypatch):
    payload = {
        "ok": True,
        "code": "sh600519",
        "source": "stockdb",
        "start": "2015-01-05",
        "end": "2026-03-20",
        "bars": 2659,
    }
    h, captured = _handler(monkeypatch)
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.coverage_range",
        lambda _code, *_a, **_k: payload,
    )
    u = urlparse("/api/data/range?code=600519&source=stockdb")
    assert h._handle_catalog_get("/api/data/range", u)
    body, code = captured[-1]
    assert code == 200
    assert body["ok"] is True
    assert body["source"] == "stockdb"
    assert body["bars"] == 2659


def test_data_range_tdx_missing_vipdoc(monkeypatch):
    h, captured = _handler(monkeypatch, raise_exc=FileNotFoundError("vipdoc not found"))
    u = urlparse("/api/data/range?code=sz000001&source=tdx_local")
    assert h._handle_catalog_get("/api/data/range", u)
    body, code = captured[-1]
    assert code == 404
    assert body["ok"] is False


@pytest.mark.skipif(
    not __import__("pathlib").Path(r"D:\tdx\vipdoc").is_dir(),
    reason="local vipdoc not present",
)
def test_data_range_live_vipdoc(monkeypatch):
    h, captured = _handler(monkeypatch)  # 真实 coverage_range
    u = urlparse("/api/data/range?code=sz000001&source=tdx")
    assert h._handle_catalog_get("/api/data/range", u)
    body, code = captured[-1]
    assert code == 200
    assert body["ok"] is True
    assert body["start"] <= body["end"]
    assert body["bars"] > 0
