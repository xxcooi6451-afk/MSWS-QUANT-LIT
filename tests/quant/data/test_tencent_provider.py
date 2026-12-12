"""Tencent provider 的解析路径测试（不触网）。

覆盖：代码规范化、K 线 JSON 解析、分钟端点解析与日期过滤、每日路径的注入接缝。
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from quant.data.providers import _core
from quant.data.providers.tencent import TencentProvider


def _kline_payload(symbol="sh600519", freq="day"):
    return {"data": {symbol: {freq: [
        ["2024-01-02", "10.0", "10.5", "10.8", "9.9", "1000", "10400"],
        ["2024-01-03", "10.5", "11.0", "11.2", "10.4", "1200", "13000"],
    ]}}}


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


def _provider_with(monkeypatch, payload, status_code=200, captured=None):
    provider = TencentProvider()
    provider.connect()

    def fake_get(url, params=None, timeout=None):
        if captured is not None:
            captured["url"] = url
            captured["params"] = params
        return _FakeResponse(payload, status_code)

    monkeypatch.setattr(provider.session, "get", fake_get)
    return provider


class TestFormatSymbol:
    @pytest.mark.parametrize("raw,expected", [
        ("600519", "sh600519"),
        ("sh600519", "sh600519"),
        ("600519.SH", "sh600519"),
        ("000001.SZ", "sz000001"),
        ("300750", "sz300750"),
        ("430047", "bj430047"),
        ("430047.BJ", "bj430047"),
        ("hk00700", "hk00700"),
        ("  600519  ", "sh600519"),
    ])
    def test_normalises(self, raw, expected):
        assert TencentProvider()._format_symbol(raw) == expected

    def test_bare_code_gets_exchange_prefix(self):
        # 回归：原实现只处理后缀，裸码会原样返回，腾讯端点要求带前缀
        assert TencentProvider()._format_symbol("600519") == "sh600519"


class TestGetBars:
    def test_parses_payload(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, _kline_payload(), captured=captured)
        out = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["600519"]
        frame = out["600519"]
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "amount"]
        assert frame.index[0] == pd.Timestamp("2024-01-02")
        assert frame["close"].iloc[1] == pytest.approx(11.0)

    def test_request_uses_prefixed_symbol(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, _kline_payload(), captured=captured)
        provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert captured["params"]["param"].startswith("sh600519,day,")

    def test_non_200_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, _kline_payload(), status_code=500)
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_missing_symbol_in_payload_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, {"data": {}})
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_empty_kline_list_is_skipped(self, monkeypatch):
        provider = _provider_with(
            monkeypatch, {"data": {"sh600519": {"day": []}}})
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_one_bad_symbol_does_not_break_the_rest(self, monkeypatch):
        provider = TencentProvider()
        provider.connect()
        calls = []

        def fake_get(url, params=None, timeout=None):
            calls.append(params["param"])
            if params["param"].startswith("sh600519"):
                raise RuntimeError("network down")
            return _FakeResponse(_kline_payload(symbol="sz000001"))

        monkeypatch.setattr(provider.session, "get", fake_get)
        out = provider.get_bars(["600519", "000001"], "2024-01-01", "2024-01-31")
        assert len(calls) == 2
        assert list(out) == ["000001"]


class TestDailyInjection:
    def test_injected_fn_is_used(self):
        provider = TencentProvider()
        provider.daily_bars_fn = lambda code, start, end: [
            {"date": "2024-01-02", "close": 1.0}]
        bars = provider._load_daily_bars("600519", "2024-01-01", "2024-01-31")
        assert bars == [{"date": "2024-01-02", "close": 1.0}]

    def test_injected_fn_returning_none_yields_empty(self):
        provider = TencentProvider()
        provider.daily_bars_fn = lambda code, start, end: None
        assert provider._load_daily_bars("600519", "2024-01-01", "2024-01-31") == []


class TestIntradayBars:
    def _install_urlopen(self, monkeypatch, payload):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps(payload).encode()

        monkeypatch.setattr(_core, "urlopen", lambda url, timeout=None: _Resp())

    def test_parses_and_filters_by_date(self, monkeypatch):
        payload = {"data": {"sh600519": {"m5": [
            ["202401021000", "10.0", "10.5", "10.8", "9.9", "100"],
            ["202401031000", "11.0", "11.5", "11.8", "10.9", "200"],
        ]}}}
        self._install_urlopen(monkeypatch, payload)
        bars = TencentProvider()._load_intraday_bars(
            "600519", "2024-01-02", "2024-01-02", "m5")
        assert len(bars) == 1
        assert bars[0]["datetime"] == "2024-01-02 10:00"
        assert bars[0]["close"] == pytest.approx(10.5)

    def test_malformed_rows_are_dropped(self, monkeypatch):
        payload = {"data": {"sh600519": {"m5": [
            ["202401021000", "10.0", "10.5", "10.8", "9.9", "100"],
            ["bad", "x"],
        ]}}}
        self._install_urlopen(monkeypatch, payload)
        bars = TencentProvider()._load_intraday_bars(
            "600519", "2024-01-01", "2024-01-31", "m5")
        assert len(bars) == 1

    def test_transport_failure_returns_empty(self, monkeypatch):
        def boom(url, timeout=None):
            raise RuntimeError("offline")

        monkeypatch.setattr(_core, "urlopen", boom)
        assert TencentProvider()._load_intraday_bars(
            "600519", "2024-01-01", "2024-01-31", "m5") == []
