"""Round 1 security hardening contracts.

These tests intentionally cover the implementation boundaries called out by
audit_round1_security_report.md.  They avoid network access and use injected
or monkeypatched collaborators.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

import pytest

from quant.data import provider as data_provider
from quant.data._envfile import load_env_file
from quant.data.provider import AkshareProvider
from quant.data.registry import CircuitBreaker
from quant.ledger.paper import PaperLedger
from quant.ledger.port import CashAdjustmentEvent
from quant.pool import filters
from quant.pool.store import PoolStore
from quant.services.backtest_service import (
    ALLOWED_DATA_SOURCES,
    _resolve_data_source,
)
from quant.services.llm_client import LLMError, chat_completion


def test_circuit_breaker_lock_has_eager_default_factory():
    lock_field = next(
        field for field in dataclasses.fields(CircuitBreaker)
        if field.name == "_lock"
    )
    assert lock_field.default_factory is not None
    assert CircuitBreaker()._lock is not None


def test_akshare_daily_fetch_passes_timeout(monkeypatch):
    captured = {}
    fake_akshare = types.ModuleType("akshare")

    def fake_hist(**kwargs):
        captured.update(kwargs)
        return

    fake_akshare.stock_zh_a_hist = fake_hist
    fake_akshare.stock_zh_a_hist_min_em = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare)

    result = AkshareProvider(request_timeout_sec=12).fetch(
        "sh600519", "2026-01-01", "2026-01-31")

    assert result.bars == []
    assert captured["timeout"] == 12


def test_akshare_intraday_fetch_is_bounded_by_timeout(monkeypatch):
    def slow_min(**_kwargs):
        time.sleep(0.2)
        return

    fake_akshare = types.ModuleType("akshare")
    fake_akshare.stock_zh_a_hist_min_em = slow_min
    fake_akshare.stock_zh_a_hist = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare)

    started = time.monotonic()
    result = AkshareProvider(request_timeout_sec=0.01).fetch(
        "sh600519", "2026-01-01", "2026-01-31", period="5m")
    elapsed = time.monotonic() - started

    assert result.bars == []
    assert elapsed < 0.2


def test_tushare_daily_fetch_is_bounded_by_timeout(monkeypatch):
    from quant.data.provider import TushareProvider

    calls = {"count": 0}

    class SlowPro:
        def daily(self, **_kwargs):
            calls["count"] += 1
            time.sleep(0.2)
            raise AssertionError("tushare call should be bounded by timeout")

    provider = TushareProvider(token="test", request_timeout_sec=0.01)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    monkeypatch.setattr(provider, "_get_pro", lambda: SlowPro())

    started = time.monotonic()
    result = provider.fetch("sh600519", "2026-01-01", "2026-01-31")
    elapsed = time.monotonic() - started

    assert result.bars == []
    assert calls["count"] == 1
    assert elapsed < 0.2


def test_env_file_overrides_process_environment_by_default(tmp_path, monkeypatch):
    env_path = tmp_path / "deploy.env"
    env_path.write_text("VIBE_TEST_API_KEY=file-secret\n", encoding="utf-8")
    monkeypatch.setenv("VIBE_TEST_API_KEY", "process-secret")

    loaded = load_env_file(str(env_path))

    assert loaded["VIBE_TEST_API_KEY"] == "file-secret"
    assert os.environ["VIBE_TEST_API_KEY"] == "file-secret"


def test_env_file_can_preserve_process_environment_explicitly(tmp_path, monkeypatch):
    env_path = tmp_path / "deploy.env"
    env_path.write_text("VIBE_TEST_API_KEY=file-secret\n", encoding="utf-8")
    monkeypatch.setenv("VIBE_TEST_API_KEY", "process-secret")

    loaded = load_env_file(str(env_path), allow_override=True)

    assert loaded["VIBE_TEST_API_KEY"] == "file-secret"
    assert os.environ["VIBE_TEST_API_KEY"] == "process-secret"


def test_env_file_logs_masked_values_only(tmp_path, monkeypatch, caplog):
    env_path = tmp_path / "deploy.env"
    env_path.write_text("VIBE_TEST_API_KEY=file-secret\n", encoding="utf-8")
    monkeypatch.delenv("VIBE_TEST_API_KEY", raising=False)

    with caplog.at_level(logging.INFO, logger="quant.data._envfile"):
        load_env_file(str(env_path))

    assert "VIBE_TEST_API_KEY" in caplog.text
    assert "file-secret" not in caplog.text
    assert "value=***" in caplog.text


def test_data_sources_are_restricted_to_explicit_allowlist():
    assert frozenset({
        "tencent", "feed", "tdx", "tdx_local", "stockdb", "stockdb_local",
    }) == ALLOWED_DATA_SOURCES
    with pytest.raises(ValueError, match="不支持的 data_source"):
        _resolve_data_source({"data_source": "dynamic.module"})


def test_pool_store_uses_private_temp_file_and_cleans_up_on_failure(
        tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    created = []

    def fail_replace(src, _dst):
        created.append(Path(src))
        raise OSError("replace failed")

    monkeypatch.setattr("quant.pool.store.Path.replace", fail_replace)
    with pytest.raises(OSError):
        store.create("backtest", "pool")

    assert created, "PoolStore should write through a temporary file"
    assert created[0].name != "pools.json.tmp"
    assert all(not path.exists() for path in created)


def test_tencent_daily_url_encodes_symbol(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        del timeout
        captured["url"] = req.full_url
        body = {"data": {"sh600519?x": {"day": []}}}
        import io
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    import deploy.core as core
    monkeypatch.setattr(core, "urlopen", fake_urlopen)
    core.tencent_klines("sh600519?x", "2026-01-01", "2026-01-31")
    assert "sh600519%3Fx" in captured["url"]


def test_tencent_intraday_url_encodes_symbol(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        del timeout
        captured["url"] = req.full_url
        body = {"data": {"sh600519?x": {"m5": []}}}
        import io
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(data_provider._core, "urlopen", fake_urlopen)
    data_provider._tencent_intraday_klines(
        "sh600519?x", "2026-01-01", "2026-01-31", "5m")
    assert "sh600519%3Fx" in captured["url"]


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self, size=-1):
        return self._body if size < 0 else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _ok_body():
    return json.dumps({
        "choices": [{"message": {"content": "ok"}}]
    }).encode("utf-8")


def test_llm_rejects_request_over_100kb(monkeypatch):
    def unreachable(*_args, **_kwargs):
        raise AssertionError("network call must not happen")

    monkeypatch.setattr("quant.services.llm_client.urlopen", unreachable)
    messages = [{"role": "user", "content": "x" * 100_001}]
    with pytest.raises(LLMError, match="request"):
        chat_completion("https://llm.test/v1", "key", "m0", messages)


def test_llm_payload_is_bounded_and_caps_tokens(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        del timeout
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(_ok_body())

    monkeypatch.setattr("quant.services.llm_client.urlopen", fake_urlopen)
    result = chat_completion(
        "https://llm.test/v1", "key", "m0",
        [{"role": "user", "content": "hello"}],
    )
    assert result == "ok"
    assert len(json.dumps(captured["payload"]).encode("utf-8")) <= 100_000
    assert captured["payload"]["max_tokens"] <= 4096


def test_llm_rejects_response_over_limit(monkeypatch):
    monkeypatch.setattr(
        "quant.services.llm_client.urlopen",
        lambda req, timeout=None: _FakeResponse(b"x" * (1024 * 1024 + 1)),  # noqa: ARG005
    )
    with pytest.raises(LLMError, match="response"):
        chat_completion("https://llm.test/v1", "key", "m0", [])


def test_filter_executor_is_global_and_bounded():
    first = filters._get_filter_executor()
    assert filters._get_filter_executor() is first
    assert first._max_workers <= 32


def test_filter_strategy_uses_global_executor(monkeypatch):
    class FakeExecutor:
        def __init__(self):
            self.calls = 0

        def map(self, func, values):
            self.calls += 1
            return [func(value) for value in values]

    fake = FakeExecutor()
    monkeypatch.setattr(filters, "_get_filter_executor", lambda: fake)

    bars = [
        {"date": "2026-01-01", "open": 1, "close": 2,
         "high": 3, "low": 1, "volume": 10},
        {"date": "2026-01-02", "open": 2, "close": 2,
         "high": 3, "low": 1, "volume": 10},
    ]
    result = filters._filter_strategy(
        ["sh600519"],
        {"strategy": "ma_cross", "params": {}, "recent": 1, "mode": "no_buy"},
        {"fetch_bars": lambda _code, _start, _end: bars,
         "gen_signals": lambda _bars, _stype, _params: [0]},
    )
    assert result == ["sh600519"]
    assert fake.calls == 1


def test_paper_ledger_fsyncs_each_event(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr("os.fsync", lambda fd: synced.append(fd))
    ledger = PaperLedger(1_000, event_log_path=str(tmp_path / "ledger.jsonl"))
    ledger.apply_cash_adjustment(CashAdjustmentEvent(1.0, "test"))
    assert len(synced) >= 2  # header and adjustment must both be durable


def test_sqlite_schema_initialization_is_explicitly_trusted_ddl():
    source = Path("quant/db.py").read_text(encoding="utf-8")
    executescript_lines = [
        line.strip() for line in source.splitlines()
        if "conn.executescript(" in line
    ]

    assert "Trusted module-level DDL only; never interpolate user input." in source
    assert executescript_lines
    assert all("# noqa: S608" in line for line in executescript_lines)
