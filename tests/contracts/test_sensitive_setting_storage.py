"""SEC-17 contract: sensitive settings must not be written to disk in plaintext."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API_SECRET = "sk-plain-secret-1234567890"
DATA_SOURCE_SECRET = "ds-plain-secret-1234567890"


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_secret_storage", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHandler:
    def __init__(self, app):
        self.app = app
        self.response = None

    def _runtime(self):
        return self.app

    def _json(self, obj, code=200):
        self.response = (obj, code)


def test_sensitive_settings_stay_out_of_plaintext_settings_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VIBE_DATA_SOURCE_KEY", raising=False)
    app = _load_app_server()
    app._SENSITIVE_SETTINGS.clear()
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(app, "SETTINGS_P", str(settings_path))
    settings_path.write_text(json.dumps({
        "model": "legacy-model",
        "api_key": "legacy-api-secret",
        "data_source_key": "legacy-data-source-secret",
    }), encoding="utf-8")

    handler = _FakeHandler(app)
    app.H.save_settings(handler, {
        "api_key": API_SECRET,
        "data_source_key": DATA_SOURCE_SECRET,
    })

    stored_text = settings_path.read_text(encoding="utf-8")
    assert API_SECRET not in stored_text
    assert DATA_SOURCE_SECRET not in stored_text
    assert "legacy-api-secret" not in stored_text
    assert "legacy-data-source-secret" not in stored_text
    assert "api_key" not in stored_text
    assert "data_source_key" not in stored_text

    assert app._get_sensitive_setting("api_key", "OPENAI_API_KEY") == API_SECRET
    assert app._get_sensitive_setting(
        "data_source_key", "VIBE_DATA_SOURCE_KEY") == DATA_SOURCE_SECRET
    assert app.get_settings()["api_key_set"] is True
    assert handler.response[0]["settings"]["api_key_set"] is True

    app._SENSITIVE_SETTINGS.clear()


def test_legacy_plaintext_settings_migrate_to_memory_and_sanitized_disk(
        tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VIBE_DATA_SOURCE_KEY", raising=False)
    app = _load_app_server()
    app._SENSITIVE_SETTINGS.clear()
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(app, "SETTINGS_P", str(settings_path))
    settings_path.write_text(json.dumps({
        "model": "legacy-model",
        "api_key": API_SECRET,
        "data_source_key": DATA_SOURCE_SECRET,
    }), encoding="utf-8")

    assert app._get_sensitive_setting("api_key", "OPENAI_API_KEY") == API_SECRET
    assert app._get_sensitive_setting(
        "data_source_key", "VIBE_DATA_SOURCE_KEY") == DATA_SOURCE_SECRET

    stored_text = settings_path.read_text(encoding="utf-8")
    assert API_SECRET not in stored_text
    assert DATA_SOURCE_SECRET not in stored_text
    assert "api_key" not in stored_text
    assert "data_source_key" not in stored_text
    assert app.get_settings()["api_key_set"] is True

    app._SENSITIVE_SETTINGS.clear()
