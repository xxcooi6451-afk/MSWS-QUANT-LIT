"""Sina provider 的解析路径测试（不触网）。

覆盖：代码规范化（后缀 / 字母前缀 / 裸码）、K 线 JSON 解析、必需列校验、
错误隔离。
"""
from __future__ import annotations

import pandas as pd
import pytest

from quant.data.providers.sina import SinaProvider

_SINA_JSON = [
    {"day": "2024-01-02", "open": "10.0", "high": "10.8", "low": "9.9",
     "close": "10.5", "volume": "1000"},
    {"day": "2024-01-03", "open": "10.5", "high": "11.2", "low": "10.4",
     "close": "11.0", "volume": "1200"},
]


class _FakeResponse:
    def __init__(self, payload, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _provider_with(monkeypatch, payload=_SINA_JSON, status_code=200,
                   text="", captured=None):
    provider = SinaProvider()
    provider.connect()

    def fake_get(url, params=None, timeout=None):
        if captured is not None:
            captured["url"] = url
            captured["params"] = params
        return _FakeResponse(payload, status_code, text)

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
        ("  600519  ", "sh600519"),
    ])
    def test_normalises(self, raw, expected):
        assert SinaProvider()._format_symbol(raw) == expected

    def test_bare_code_gets_exchange_prefix(self):
        # 回归：原实现只处理后缀，裸码原样返回，新浪端点要求带前缀
        assert SinaProvider()._format_symbol("600519") == "sh600519"


class TestGetBars:
    def test_parses_json_payload(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, captured=captured)
        out = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["600519"]
        frame = out["600519"]
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "amount"]
        assert frame.index[0] == pd.Timestamp("2024-01-02")
        assert frame["close"].iloc[1] == pytest.approx(11.0)

    def test_request_uses_prefixed_symbol(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, captured=captured)
        provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert captured["params"]["symbol"] == "sh600519"
        assert captured["params"]["begin_date"] == "20240101"

    def test_paren_wrapped_payload_is_parsed(self, monkeypatch):
        import json
        body = "(" + json.dumps(_SINA_JSON) + ")"
        provider = _provider_with(
            monkeypatch, payload=ValueError("not json"), text=body)
        out = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["600519"]

    def test_amount_is_derived_when_column_absent(self, monkeypatch):
        provider = _provider_with(monkeypatch)
        frame = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")["600519"]
        assert frame["amount"].iloc[0] == pytest.approx(10.5 * 1000)

    def test_missing_required_column_is_skipped(self, monkeypatch):
        payload = [{"day": "2024-01-02", "open": "10.0", "close": "10.5"}]
        provider = _provider_with(monkeypatch, payload=payload)
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_empty_payload_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, payload=[])
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_non_200_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, status_code=500)
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_one_bad_symbol_does_not_break_the_rest(self, monkeypatch):
        provider = SinaProvider()
        provider.connect()
        calls = []

        def fake_get(url, params=None, timeout=None):
            calls.append(params["symbol"])
            if params["symbol"] == "sh600519":
                raise RuntimeError("network down")
            return _FakeResponse(_SINA_JSON)

        monkeypatch.setattr(provider.session, "get", fake_get)
        out = provider.get_bars(["600519", "000001"], "2024-01-01", "2024-01-31")
        assert calls == ["sh600519", "sz000001"]
        assert list(out) == ["000001"]
