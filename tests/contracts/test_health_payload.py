"""P2-3 / 检修：/api/health 必须暴露 auth 姿态与 optional_deps。"""

from __future__ import annotations

from deploy import http_get_routes


class _App:
    class _Guard:
        disabled = False

    _AUTH_GUARD = _Guard()


def test_health_includes_auth_and_optional_deps(monkeypatch):
    monkeypatch.delenv("VIBE_AUTH_DISABLED", raising=False)
    captured = []

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _runtime(self):
            return _App()

        def _json(self, obj, code=200):
            captured.append((obj, code))

    FakeHandler()._handle_health()
    body, code = captured[-1]
    assert code == 200
    assert body["ok"] is True
    assert "auth_disabled" in body
    assert body["auth_disabled"] is False
    assert "disk_warn" in body
    assert isinstance(body["disk_warn"], bool)
    assert isinstance(body["optional_deps"], dict)
    assert "fastapi" in body["optional_deps"]
    assert "tdxdata" in body["optional_deps"]
    assert all(isinstance(v, bool) for v in body["optional_deps"].values())


def test_health_reports_auth_disabled_from_env(monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
    captured = []

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _runtime(self):
            return _App()

        def _json(self, obj, code=200):
            captured.append((obj, code))

    FakeHandler()._handle_health()
    assert captured[-1][0]["auth_disabled"] is True
