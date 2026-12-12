"""Default anchor transport lives in services/ (network is allowed there only)."""
from __future__ import annotations

from quant.services import anchor_transport
from quant.services.anchor_transport import post_json


class _FakeResponse:
    def __init__(self, status: int):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_post_json_posts_the_payload(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["body"] = req.data
        captured["timeout"] = timeout
        return _FakeResponse(200)

    monkeypatch.setattr(anchor_transport._request, "urlopen", fake_urlopen)

    assert post_json("https://example.test/anchor", {"entry_count": 3}) is True
    assert captured["url"] == "https://example.test/anchor"
    assert captured["method"] == "POST"
    assert b'"entry_count": 3' in captured["body"]
    assert captured["timeout"] == anchor_transport._TIMEOUT_SECONDS


def test_post_json_rejects_non_2xx(monkeypatch):
    monkeypatch.setattr(
        anchor_transport._request,
        "urlopen",
        lambda _req, _timeout=None: _FakeResponse(500),
    )
    assert post_json("https://example.test/a", {}) is False


def test_post_json_never_raises(monkeypatch):
    def boom(_req, _timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(anchor_transport._request, "urlopen", boom)
    assert post_json("https://example.test/a", {}) is False
