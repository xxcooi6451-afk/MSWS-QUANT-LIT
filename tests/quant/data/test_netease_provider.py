"""NetEase provider 的解析路径测试（不触网）。

覆盖：代码规范化（后缀/字母前缀/裸码）、GBK CSV 解析、必需列校验、
错误隔离。
"""
from __future__ import annotations

import pandas as pd
import pytest

from quant.data.providers.netease import NetEaseProvider

_CSV = (
    "日期,开盘价,最高价,最低价,收盘价,成交量,成交金额\n"
    "2024-01-02,10.0,10.8,9.9,10.5,1000,10400\n"
    "2024-01-03,10.5,11.2,10.4,11.0,1200,13000\n"
).encode("gbk")


class _FakeResponse:
    def __init__(self, content, status_code=200):
        self.content = content
        self.status_code = status_code


def _provider_with(monkeypatch, content=_CSV, status_code=200, captured=None):
    provider = NetEaseProvider()
    provider.connect()

    def fake_get(url, params=None, timeout=None):
        if captured is not None:
            captured["url"] = url
            captured["params"] = params
        return _FakeResponse(content, status_code)

    monkeypatch.setattr(provider.session, "get", fake_get)
    return provider


class TestFormatSymbol:
    @pytest.mark.parametrize("raw,expected", [
        # 后缀形式
        ("600519.SH", "0600519"),
        ("000001.SZ", "1000001"),
        ("00700.HK", "200700"),
        # 字母前缀形式（registry 标准化后的形态）
        ("sh600519", "0600519"),
        ("sz000001", "1000001"),
        ("hk00700", "200700"),
        # 裸 6 位码
        ("600519", "0600519"),
        ("000001", "1000001"),
        ("300750", "1300750"),
        ("  600519  ", "0600519"),
    ])
    def test_normalises(self, raw, expected):
        assert NetEaseProvider()._format_symbol(raw) == expected

    def test_registry_style_symbol_is_accepted(self):
        # 回归：registry 会把代码标准化成 sh600519，原实现不认识这种形态，
        # 会原样传给网易端点（要求 0/1 数字前缀），取数必然失败。
        assert NetEaseProvider()._format_symbol("sh600519") == "0600519"

    def test_unknown_prefix_is_returned_as_is(self):
        assert NetEaseProvider()._format_symbol("bj830799") == "bj830799"


class TestGetBars:
    def test_parses_gbk_csv(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, captured=captured)
        out = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["600519"]
        frame = out["600519"]
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "amount"]
        assert frame.index[0] == pd.Timestamp("2024-01-02")
        assert frame["close"].iloc[1] == pytest.approx(11.0)

    def test_request_uses_numeric_prefix(self, monkeypatch):
        captured = {}
        provider = _provider_with(monkeypatch, captured=captured)
        provider.get_bars(["sh600519"], "2024-01-01", "2024-01-31")
        assert captured["params"]["code"] == "0600519"

    def test_amount_is_derived_when_column_absent(self, monkeypatch):
        csv_bytes = (
            "日期,开盘价,最高价,最低价,收盘价,成交量\n"
            "2024-01-02,10.0,10.8,9.9,10.5,1000\n"
        ).encode("gbk")
        provider = _provider_with(monkeypatch, content=csv_bytes)
        frame = provider.get_bars(["600519"], "2024-01-01", "2024-01-31")["600519"]
        assert frame["amount"].iloc[0] == pytest.approx(10.5 * 1000)

    def test_missing_required_column_is_skipped(self, monkeypatch):
        csv_bytes = (
            "日期,开盘价,收盘价,成交量\n"
            "2024-01-02,10.0,10.5,1000\n"
        ).encode("gbk")
        provider = _provider_with(monkeypatch, content=csv_bytes)
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_non_200_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, status_code=500)
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_header_only_response_is_skipped(self, monkeypatch):
        provider = _provider_with(monkeypatch, content=b"(\xe6\x97\xa5\xe6\x9c\x9f)\n")
        assert provider.get_bars(["600519"], "2024-01-01", "2024-01-31") == {}

    def test_one_bad_symbol_does_not_break_the_rest(self, monkeypatch):
        provider = NetEaseProvider()
        provider.connect()
        calls = []

        def fake_get(url, params=None, timeout=None):
            calls.append(params["code"])
            if params["code"] == "0600519":
                raise RuntimeError("network down")
            return _FakeResponse(_CSV)

        monkeypatch.setattr(provider.session, "get", fake_get)
        out = provider.get_bars(["600519", "000001"], "2024-01-01", "2024-01-31")
        assert calls == ["0600519", "1000001"]
        assert list(out) == ["000001"]
