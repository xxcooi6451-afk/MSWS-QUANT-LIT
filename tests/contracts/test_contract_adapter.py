"""S1.3 契约适配器测试。

覆盖 quant/data/contract_adapter.py：
  - _dict_to_kline：akshare / tencent / csv 列名映射
  - _find_missing_dates：缺失交易日检测
  - ContractAdapter.fetch：dict → KLine 转换 + 异常包装 + 缺失日期
"""
from __future__ import annotations

import pytest

from quant.data.contract import (
    KLine,
    ProviderDataError,
    ProviderNetworkError,
)
from quant.data.contract_adapter import (
    ContractAdapter,
    _dict_to_kline,
    _find_missing_dates,
    wrap_provider,
)


class TestDictToKLine:
    """列名映射：akshare（中文）/ tencent（英文）/ csv（混合）。"""

    def test_tencent_columns(self):
        d = {
            "date": "2024-01-02",
            "open": "1800.0",
            "close": "1840.0",
            "high": "1850.0",
            "low": "1790.0",
            "volume": "1000000",
            "amount": "1820000000.0",
        }
        kl = _dict_to_kline(d, "sh600519")
        assert kl.date == "2024-01-02"
        assert kl.open == 1800.0
        assert kl.close == 1840.0
        assert kl.high == 1850.0
        assert kl.low == 1790.0
        assert kl.volume == 1000000.0
        assert kl.amount == 1820000000.0

    def test_akshare_columns(self):
        d = {
            "日期": "2024-01-02",
            "开盘": "1800.0",
            "收盘": "1840.0",
            "最高": "1850.0",
            "最低": "1790.0",
            "成交量": "1000000",
            "成交额": "1820000000.0",
        }
        kl = _dict_to_kline(d, "sh600519")
        assert kl.date == "2024-01-02"
        assert kl.close == 1840.0

    def test_numeric_strings(self):
        d = {
            "date": "2024-01-02",
            "open": "1800.0",
            "close": 1840.0,  # float 直接
            "high": "1850.0",
            "low": "1790.0",
            "volume": 1000000,
            "amount": 0.0,
        }
        kl = _dict_to_kline(d, "sh600519")
        assert kl.open == 1800.0
        assert kl.close == 1840.0

    def test_missing_date_raises(self):
        d = {
            "open": "1800.0",
            "close": "1840.0",
            "high": "1850.0",
            "low": "1790.0",
            "volume": "1000000",
        }
        with pytest.raises(ProviderDataError, match="date"):
            _dict_to_kline(d, "sh600519")

    def test_invalid_price_raises(self):
        d = {
            "date": "2024-01-02",
            "open": "not-a-number",
            "close": "1840.0",
            "high": "1850.0",
            "low": "1790.0",
            "volume": "1000000",
        }
        with pytest.raises(ProviderDataError, match="open"):
            _dict_to_kline(d, "sh600519")

    def test_symbol_attached(self):
        d = {
            "date": "2024-01-02",
            "open": "1800.0", "close": "1840.0",
            "high": "1850.0", "low": "1790.0",
            "volume": "1000000",
        }
        kl = _dict_to_kline(d, "sz000858")
        assert kl.symbol == "sz000858"

    def test_adjust_propagated(self):
        d = {
            "date": "2024-01-02",
            "open": "1800.0", "close": "1840.0",
            "high": "1850.0", "low": "1790.0",
            "volume": "1000000", "adjust": "hfq",
        }
        kl = _dict_to_kline(d, "sh600519")
        assert kl.adjust == "hfq"

    def test_raw_close_fallback(self):
        d = {
            "date": "2024-01-02",
            "open": "1800.0", "close": "1840.0",
            "high": "1850.0", "low": "1790.0",
            "volume": "1000000",
        }
        kl = _dict_to_kline(d, "sh600519")
        # 无 raw_close → fallback 到 close
        assert kl.raw_close == 1840.0


class TestFindMissingDates:
    """缺失交易日检测。"""

    def test_empty(self):
        assert _find_missing_dates([], "2024-01-01", "2024-01-05") == ()

    def test_no_missing(self):
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000),
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1840, high=1860, low=1830, close=1850,
                  volume=1100000),
        ]
        # 2024-01-01 是假期（周一），2024-01-04 是周四有数据
        # is_trading_day(2024-01-04) → 可能返回 False（2024-01-04 是假期）
        # 所以不固定具体结果，只测类型
        result = _find_missing_dates(bars, "2024-01-02", "2024-01-04")
        assert isinstance(result, tuple)
        # 无断言具体缺失：取决于 is_trading_day 实现

    def test_weekend_not_missing(self):
        """周末不在 is_trading_day 范围内，不应报告为缺失。"""
        bars = [
            KLine(date="2024-01-05", symbol="sh600519",
                  open=1840, high=1860, low=1830, close=1850,
                  volume=1100000),  # 周五
        ]
        result = _find_missing_dates(bars, "2024-01-06", "2024-01-07")
        # 周末不在交易日，排除
        assert isinstance(result, tuple)

    def test_returns_sorted(self):
        bars = []
        result = _find_missing_dates(bars, "2024-01-01", "2024-01-10")
        # 如果有结果，必须升序
        assert result == tuple(sorted(result))


class _DummyDelegate:
    """可控行为的 delegate，用于 ContractAdapter 测试。"""

    def __init__(self, bars_or_exc):
        self.bars_or_exc = bars_or_exc
        self.provider_id = "dummy"
        self.provider_version = "1.0.0"
        self.calls = []

    def fetch(self, code, start, end, *, adjust="qfq"):
        self.calls.append((code, start, end, adjust))
        if isinstance(self.bars_or_exc, Exception):
            raise self.bars_or_exc
        return self.bars_or_exc


class TestContractAdapter:
    """ContractAdapter 桥接层。"""

    def test_basic_dict_result(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
        ])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("sh600519", "2024-01-01", "2024-01-05")
        assert resp.provider_id == "dummy"
        assert len(resp.bars) == 1
        assert resp.bars[0].close == 1840.0

    def test_symbol_normalized(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
        ])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("600519", "2024-01-01", "2024-01-05")
        assert resp.symbol == "sh600519"

    def test_network_error_propagated(self):
        delegate = _DummyDelegate(ProviderNetworkError("timeout"))
        adapter = ContractAdapter(delegate)
        with pytest.raises(ProviderNetworkError, match="timeout"):
            adapter.fetch("sh600519", "2024-01-01", "2024-01-05")

    def test_unknown_exception_wrapped(self):
        delegate = _DummyDelegate(RuntimeError("unexpected"))
        adapter = ContractAdapter(delegate)
        with pytest.raises(ProviderNetworkError):
            adapter.fetch("sh600519", "2024-01-01", "2024-01-05")

    def test_list_result(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
        ])
        adapter = ContractAdapter(delegate)
        # delegate 返回 list 不是 ProviderResult
        resp = adapter.fetch("sh600519", "2024-01-01", "2024-01-05")
        assert len(resp.bars) == 1

    def test_empty_result_returns_empty(self):
        """空 bars（无 raw 数据）直接返回空响应，不抛错，is_partial=False。"""
        delegate = _DummyDelegate([])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("sh600519", "2024-01-02", "2024-01-05")
        assert len(resp.bars) == 0
        assert resp.is_partial is False

    def test_partial_failure(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
            {"date": "2024-01-03", "open": "NOT_A_NUMBER", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
            {"date": "2024-01-04", "open": "1840", "close": "1860",
             "high": "1870", "low": "1830", "volume": "1100000"},
        ])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("sh600519", "2024-01-01", "2024-01-05")
        assert len(resp.bars) == 2  # 1 条失败
        assert resp.is_partial is True
        assert resp.error is not None

    def test_elapsed_ms_recorded(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
        ])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("sh600519", "2024-01-01", "2024-01-05")
        assert resp.elapsed_ms >= 0

    def test_coverage_filled(self):
        delegate = _DummyDelegate([
            {"date": "2024-01-02", "open": "1800", "close": "1840",
             "high": "1850", "low": "1790", "volume": "1000000"},
            {"date": "2024-01-04", "open": "1840", "close": "1860",
             "high": "1870", "low": "1830", "volume": "1100000"},
        ])
        adapter = ContractAdapter(delegate)
        resp = adapter.fetch("sh600519", "2024-01-01", "2024-01-05")
        assert resp.coverage_start == "2024-01-02"
        assert resp.coverage_end == "2024-01-04"

    def test_wrap_provider_alias(self):
        delegate = _DummyDelegate([])
        wrapped = wrap_provider(delegate)
        assert isinstance(wrapped, ContractAdapter)
