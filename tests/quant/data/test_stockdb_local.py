"""StockDB bars 规范化与多周期加载（不依赖实盘端口）。"""
from __future__ import annotations

from quant.data.providers.stockdb_local import (
    _norm_bar,
    load_multi_tf_bars,
    read_stockdb_bars,
)


class _FakeRD:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get_data(self, code, **kwargs):
        self.calls.append((code, kwargs))
        freq = kwargs.get("frequency") or "1d"
        if callable(self.payload):
            return self.payload(code, freq, kwargs)
        return self.payload.get(freq, [])


def test_norm_bar_daily_and_minute():
    d = _norm_bar(
        {
            "date": 20261203,
            "open": 10,
            "high": 11,
            "low": 9.5,
            "close": 10.5,
            "volume": 1000,
            "amount": 1e6,
        },
        period="1d",
    )
    assert d["date"] == "2026-12-03"
    assert d["close"] == 10.5
    m = _norm_bar(
        {
            "date": 20261203103500,
            "open": 10,
            "high": 11,
            "low": 9.5,
            "close": 10.2,
            "volume": 500,
            "amount": 5e5,
        },
        period="5m",
    )
    assert m["datetime"] == "2026-12-03 10:35"
    assert m["period"] == "5m"


def test_read_stockdb_bars_uses_frequency():
    rd = _FakeRD(
        {
            "15m": [
                {
                    "date": 20261203100000,
                    "open": 1,
                    "high": 2,
                    "low": 1,
                    "close": 1.5,
                    "volume": 10,
                    "amount": 100,
                }
            ]
        }
    )
    bars = read_stockdb_bars(
        "600519", frequency="15m", start="20261201", end="N", rd=rd
    )
    assert len(bars) == 1
    assert bars[0]["period"] == "15m"
    assert rd.calls[0][1]["frequency"] == "15m"
    assert rd.calls[0][1]["end"] == "N"
    assert rd.calls[0][1]["fq"] == "qfq"


def test_norm_bar_keeps_stockdb_day_fields():
    from quant.data.providers.stockdb_local import _norm_bar

    d = _norm_bar(
        {
            "date": 20261203,
            "open": 10,
            "high": 11,
            "low": 9.5,
            "close": 10.5,
            "volume": 1000,
            "amount": 1e6,
            "turnover": 1.42,
            "float_mv": 1.3e10,
            "name": "测试",
            "pct_chg": -0.67,
            "amplitude": 2.38,
        },
        period="1d",
    )
    assert d["turnover"] == 1.42
    assert d["float_mv"] == 1.3e10
    assert d["name"] == "测试"
    assert d["pct_chg"] == -0.67


def test_load_multi_tf_queries_each_freq_independently():
    def payload(code, freq, kwargs):
        assert code == "600519"
        base = 20261203100000 if freq != "1d" else 20261203
        return [
            {
                "date": base,
                "open": 1,
                "high": 2,
                "low": 1,
                "close": 1.5,
                "volume": 10,
                "amount": 100,
            }
        ]

    rd = _FakeRD(payload)
    out = load_multi_tf_bars("600519", rd=rd, day_lookback=30, minute_lookback_days=5)
    assert set(out) == {"1d", "5m", "15m", "30m", "60m"}
    freqs = [c[1]["frequency"] for c in rd.calls]
    assert freqs == ["1d", "5m", "15m", "30m", "60m"]
    assert all(len(v) == 1 for v in out.values())


def test_load_multi_tf_short_circuits_when_not_ready():
    import quant.data.providers.stockdb_local as mod

    orig_preflight = mod.preflight
    orig_connect = mod.connect_rd
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("connect_rd should not run")

    mod.preflight = lambda **kwargs: {"ok": False, "error": "down"}  # type: ignore
    mod.connect_rd = boom  # type: ignore
    try:
        out = mod.load_multi_tf_bars("600519")
        assert out == {"1d": [], "5m": [], "15m": [], "30m": [], "60m": []}
        assert called["n"] == 0
    finally:
        mod.preflight = orig_preflight
        mod.connect_rd = orig_connect


def test_preflight_exposes_hint_and_cache():
    from quant.data.providers import stockdb_local as mod

    mod._PREFLIGHT_CACHE.update({"key": "", "ts": 0.0, "result": None})
    # 不可达端口：快速失败 + 写入缓存
    first = mod.preflight(host="127.0.0.1", port=1, force=True)
    assert first["ok"] is False
    assert first.get("sdk_ok") in (True, False)
    assert "hint" in first and first["hint"]
    assert first.get("cached") is False
    second = mod.preflight(host="127.0.0.1", port=1, force=False)
    assert second.get("cached") is True
    assert second.get("error") == first.get("error")


def test_smoke_stockdb_short_circuits_when_down():
    from quant.data.providers import stockdb_local as mod

    orig = mod.preflight
    mod.preflight = lambda **kwargs: {  # type: ignore
        "ok": False,
        "error": "down",
        "hint": "请启动 stockdb.exe",
        "sdk_ok": True,
        "tcp_ok": False,
    }
    try:
        out = mod.smoke_stockdb("600519")
        assert out["ok"] is False
        assert out["error"] == "down"
        assert "stockdb" in (out.get("hint") or "")
        assert out["coverage"]["1d"] == 0
    finally:
        mod.preflight = orig


def test_health_check_includes_schedule_and_diagnosis(monkeypatch):
    from quant.data.providers import stockdb_local as mod

    monkeypatch.setattr(
        mod,
        "preflight",
        lambda **kwargs: {
            "ok": False,
            "error": "down",
            "hint": "请启动",
            "host": "127.0.0.1",
            "port": 7899,
            "sdk_ok": True,
            "tcp_ok": False,
        },
    )

    def fake_diagnose(home, host, port):
        return {
            "ok": False,
            "diagnosis": "stuck_process",
            "stuck_not_listening": True,
            "process_alive": True,
            "pids": [11],
            "hint": "进程在但不监听，执行 heal",
            "schedule": {"daily": "收盘后更新", "heal": "heal", "avoid": "禁远程"},
        }

    monkeypatch.setattr(
        "scripts.stockdb_supervisor.diagnose_stockdb",
        fake_diagnose,
        raising=False,
    )
    # 直接注入 import 路径：health_check 内部 from scripts...
    import scripts.stockdb_supervisor as sup

    monkeypatch.setattr(sup, "diagnose_stockdb", fake_diagnose)

    out = mod.health_check()
    assert out["ok"] is False
    assert out["diagnosis"] == "stuck_process"
    assert out["stuck_not_listening"] is True
    assert out["pids"] == [11]
    assert "heal" in (out.get("hint") or "")
    assert out["schedule"]["avoid"]
