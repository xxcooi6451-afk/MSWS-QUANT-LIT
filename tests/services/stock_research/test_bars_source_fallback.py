"""SIRE 浪 1：研究日线 StockDB 优先 + 降级路径。"""
from __future__ import annotations

from deploy.http_get_routes import GetRouteMixin


def test_research_bars_prefer_stockdb(monkeypatch):
    calls = {"stockdb": 0, "tdx": 0, "tencent": 0}

    monkeypatch.setenv("SIRE_BARS_STOCKDB_FIRST", "1")

    def fake_preflight(**_kwargs):
        return {"ok": True}

    def fake_read_stockdb_bars(code, **kwargs):
        calls["stockdb"] += 1
        assert kwargs.get("frequency") == "1d"
        return [
            {
                "date": "2026-12-01",
                "open": 10.0,
                "high": 11.0,
                "low": 9.5,
                "close": 10.5,
                "volume": 1000.0,
                "amount": 10000.0,
            }
        ]

    def boom_tdx(*_a, **_k):
        calls["tdx"] += 1
        raise AssertionError("TDX should not be called when StockDB succeeds")

    def boom_tencent(*_a, **_k):
        calls["tencent"] += 1
        raise AssertionError("tencent should not be called when StockDB succeeds")

    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.preflight", fake_preflight,
    )
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.read_stockdb_bars",
        fake_read_stockdb_bars,
    )
    monkeypatch.setattr(
        "quant.data.providers.tdx_local.read_day_bars", boom_tdx,
    )
    monkeypatch.setattr(
        "deploy.core.tencent_klines", boom_tencent,
    )

    bars = GetRouteMixin._load_bars_tdx_first("600519", "2026-01-01", "2026-12-01")
    assert len(bars) == 1
    assert bars[0]["close"] == 10.5
    assert calls["stockdb"] == 1
    assert calls["tdx"] == 0
    assert calls["tencent"] == 0


def test_research_bars_fallback_tdx_when_stockdb_empty(monkeypatch):
    monkeypatch.setenv("SIRE_BARS_STOCKDB_FIRST", "1")

    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.preflight",
        lambda **_k: {"ok": True},
    )
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.read_stockdb_bars",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "quant.data.providers.tdx_local.read_day_bars",
        lambda *_a, **_k: [
            {"date": "2026-11-01", "open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 10}
        ],
    )
    monkeypatch.setattr(
        "deploy.core.tencent_klines",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no tencent")),
    )

    bars = GetRouteMixin._load_bars_tdx_first("000001", "2026-01-01", "2026-12-01")
    assert bars[0]["close"] == 1.5


def test_research_bars_fallback_when_stockdb_not_ready(monkeypatch):
    monkeypatch.setenv("SIRE_BARS_STOCKDB_FIRST", "1")
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.preflight",
        lambda **_k: {"ok": False, "hint": "not running"},
    )
    monkeypatch.setattr(
        "quant.data.providers.tdx_local.read_day_bars",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "deploy.core.tencent_klines",
        lambda *_a, **_k: [
            {"date": "2026-10-01", "open": 5, "high": 6, "low": 4, "close": 5.5, "volume": 1}
        ],
    )
    bars = GetRouteMixin._load_bars_tdx_first("300750", "2026-01-01", "2026-12-01")
    assert bars[0]["close"] == 5.5


def test_research_bars_can_disable_stockdb_first(monkeypatch):
    monkeypatch.setenv("SIRE_BARS_STOCKDB_FIRST", "0")
    called = {"stockdb": False}

    def spy_preflight(**_k):
        called["stockdb"] = True
        return {"ok": True}

    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.preflight", spy_preflight,
    )
    monkeypatch.setattr(
        "quant.data.providers.tdx_local.read_day_bars",
        lambda *_a, **_k: [
            {"date": "2026-09-01", "open": 2, "high": 3, "low": 1, "close": 2.5, "volume": 1}
        ],
    )
    bars = GetRouteMixin._load_bars_tdx_first("600000", "2026-01-01", "2026-12-01")
    assert bars[0]["close"] == 2.5
    assert called["stockdb"] is False
