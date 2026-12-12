"""AKShare provider 的解析路径测试。

用注入到 ``sys.modules`` 的假 akshare 驱动，不触网、不依赖真实安装。
覆盖：代码规范化、中文列名映射、必需列校验、amount 派生、频率/复权映射、
单标的失败隔离。
"""
from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from quant.data.providers import AdjustType, DataFrequency
from quant.data.providers.akshare import AKShareProvider


def _frame():
    return pd.DataFrame({
        "日期": ["2024-01-02", "2024-01-03"],
        "开盘": [10.0, 10.5],
        "收盘": [10.5, 11.0],
        "最高": [10.8, 11.2],
        "最低": [9.9, 10.4],
        "成交量": [1000, 1200],
        "成交额": [10400.0, 13000.0],
    })


def _install_fake(monkeypatch, daily=None, minute=None, record=None):
    mod = types.ModuleType("akshare")

    def stock_zh_a_hist(**kwargs):
        if record is not None:
            record.append(("daily", kwargs))
        return daily

    def stock_zh_a_hist_min_em(**kwargs):
        if record is not None:
            record.append(("minute", kwargs))
        return minute

    mod.stock_zh_a_hist = stock_zh_a_hist
    mod.stock_zh_a_hist_min_em = stock_zh_a_hist_min_em
    monkeypatch.setitem(sys.modules, "akshare", mod)
    return mod


class TestFormatSymbol:
    @pytest.mark.parametrize("raw,expected", [
        ("600519", "600519"),
        ("sh600519", "600519"),
        ("SH600519", "600519"),
        ("600519.SH", "600519"),
        ("000001.SZ", "000001"),
        ("bj430047", "430047"),
        ("  300750  ", "300750"),
    ])
    def test_normalises_prefixes_and_suffixes(self, raw, expected):
        assert AKShareProvider()._format_symbol(raw) == expected


class TestGetBars:
    def test_parses_daily_frame(self, monkeypatch):
        _install_fake(monkeypatch, daily=_frame())
        out = AKShareProvider().get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["600519"]
        frame = out["600519"]
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "amount"]
        assert frame.index[0] == pd.Timestamp("2024-01-02")
        assert frame["close"].iloc[1] == pytest.approx(11.0)

    def test_amount_is_derived_when_absent(self, monkeypatch):
        _install_fake(monkeypatch, daily=_frame().drop(columns=["成交额"]))
        frame = AKShareProvider().get_bars(
            ["600519"], "2024-01-01", "2024-01-31")["600519"]
        assert frame["amount"].iloc[0] == pytest.approx(10.5 * 1000)

    def test_missing_required_column_skips_symbol(self, monkeypatch):
        _install_fake(monkeypatch, daily=_frame().drop(columns=["最高"]))
        assert AKShareProvider().get_bars(
            ["600519"], "2024-01-01", "2024-01-31") == {}

    def test_empty_and_none_frames_are_skipped(self, monkeypatch):
        _install_fake(monkeypatch, daily=pd.DataFrame())
        assert AKShareProvider().get_bars(
            ["600519"], "2024-01-01", "2024-01-31") == {}
        _install_fake(monkeypatch, daily=None)
        assert AKShareProvider().get_bars(
            ["600519"], "2024-01-01", "2024-01-31") == {}

    def test_symbol_prefix_is_stripped_before_the_api_call(self, monkeypatch):
        calls = []
        _install_fake(monkeypatch, daily=_frame(), record=calls)
        AKShareProvider().get_bars(["sh600519"], "2024-01-01", "2024-01-31")
        assert calls[0][1]["symbol"] == "600519"

    def test_date_range_is_compact(self, monkeypatch):
        calls = []
        _install_fake(monkeypatch, daily=_frame(), record=calls)
        AKShareProvider().get_bars(["600519"], "2024-01-01", "2024-01-31")
        assert calls[0][1]["start_date"] == "20240101"
        assert calls[0][1]["end_date"] == "20240131"

    def test_adjust_maps_to_akshare_codes(self, monkeypatch):
        calls = []
        _install_fake(monkeypatch, daily=_frame(), record=calls)
        AKShareProvider().get_bars(["600519"], "2024-01-01", "2024-01-31",
                                   adjust=AdjustType.NONE)
        assert calls[0][1]["adjust"] == ""
        calls.clear()
        AKShareProvider().get_bars(["600519"], "2024-01-01", "2024-01-31",
                                   adjust=AdjustType.BACKWARD)
        assert calls[0][1]["adjust"] == "hfq"

    def test_minute_frequency_uses_min_em_endpoint(self, monkeypatch):
        calls = []
        minute = _frame().rename(columns={"日期": "时间"})
        _install_fake(monkeypatch, daily=_frame(), minute=minute, record=calls)
        out = AKShareProvider().get_bars(["600519"], "2024-01-01", "2024-01-31",
                                         frequency=DataFrequency.MINUTE_5)
        assert calls[0][0] == "minute"
        assert calls[0][1]["period"] == "5"
        assert "600519" in out

    def test_one_bad_symbol_does_not_break_the_rest(self, monkeypatch):
        calls = []

        def flaky(**kwargs):
            calls.append(kwargs["symbol"])
            if kwargs["symbol"] == "600519":
                raise RuntimeError("network down")
            return _frame()

        mod = _install_fake(monkeypatch, daily=_frame(), record=None)
        mod.stock_zh_a_hist = flaky
        out = AKShareProvider().get_bars(
            ["600519", "000001"], "2024-01-01", "2024-01-31")
        assert calls == ["600519", "000001"]
        assert list(out) == ["000001"]

    def test_unavailable_module_returns_empty(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "akshare", None)
        assert AKShareProvider().get_bars(
            ["600519"], "2024-01-01", "2024-01-31") == {}


class TestFetch:
    def test_returns_provider_result(self, monkeypatch):
        _install_fake(monkeypatch, daily=_frame())
        result = AKShareProvider().fetch("600519", "2024-01-01", "2024-01-31")
        assert result.request.provider_id == "akshare"
        assert result.request.records == 2
        first = result.bars[0]
        assert first["date"] == "2024-01-02"
        assert first["close"] == pytest.approx(10.5)
        assert "datetime" not in first          # 日线不带时间戳字段

    def test_minute_period_adds_datetime(self, monkeypatch):
        minute = _frame().rename(columns={"日期": "时间"})
        _install_fake(monkeypatch, daily=_frame(), minute=minute)
        result = AKShareProvider().fetch(
            "600519", "2024-01-01", "2024-01-31", period="5m")
        assert result.bars
        assert "datetime" in result.bars[0]

    def test_is_fail_soft_on_upstream_error(self, monkeypatch):
        mod = _install_fake(monkeypatch, daily=_frame())

        def boom(**kwargs):
            raise RuntimeError("upstream down")

        mod.stock_zh_a_hist = boom
        result = AKShareProvider().fetch("600519", "2024-01-01", "2024-01-31")
        assert result.bars == []
        assert result.request.records == 0

    def test_unknown_period_falls_back_to_daily(self, monkeypatch):
        _install_fake(monkeypatch, daily=_frame())
        result = AKShareProvider().fetch(
            "600519", "2024-01-01", "2024-01-31", period="2d")
        assert result.bars and "datetime" not in result.bars[0]
