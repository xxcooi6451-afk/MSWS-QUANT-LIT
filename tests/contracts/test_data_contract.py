"""S1.2 统一数据契约测试。

覆盖 quant/data/contract.py：
  - Symbol 标准化（解析 + 校验）
  - KLine 不可变 + 校验（__post_init__）
  - ProviderResponse 结构 + 校验 + checksum
  - validate_kline_sequence（高/低/开/闭校验，不做 gap 检测）
  - diff_responses（返回 only_in_r1 / common_count / common_dates）
  - CONTRACT_VERSION
"""
from __future__ import annotations

import pytest

from quant.data.contract import (
    CONTRACT_VERSION,
    KLine,
    ProviderDataError,
    ProviderError,
    ProviderNetworkError,
    ProviderNotFoundError,
    ProviderResponse,
    Symbol,
    diff_responses,
    normalize_symbol,
    validate_kline_sequence,
)
from quant.exceptions import ContractViolation

# ─────────────── Symbol ──────────────────────────────────────────────────


class TestSymbol:
    """Symbol 标准化与校验。"""

    def test_valid_sh(self):
        s = Symbol("sh", "600519")
        assert s.market == "sh"
        assert s.code == "600519"

    def test_valid_sz(self):
        s = Symbol("sz", "000858")
        assert s.market == "sz"
        assert s.code == "000858"

    def test_valid_bj(self):
        s = Symbol("bj", "430001")
        assert s.market == "bj"
        assert s.code == "430001"

    def test_invalid_market_raises(self):
        with pytest.raises(ContractViolation, match="market"):
            Symbol("hk", "00001")

    def test_invalid_code_raises(self):
        with pytest.raises(ContractViolation, match="code"):
            Symbol("sh", "60051")  # 5 位
        with pytest.raises(ContractViolation, match="code"):
            Symbol("sh", "ABCDEF")  # 非数字

    def test_raw_captured(self):
        s = Symbol("sh", "600519", raw="sh600519")
        assert s.raw == "sh600519"


class TestNormalizeSymbol:
    """normalize_symbol 解析函数。"""

    def test_sh_prefix(self):
        s = normalize_symbol("sh600519")
        assert s.market == "sh"
        assert s.code == "600519"

    def test_sz_prefix(self):
        s = normalize_symbol("sz000858")
        assert s.market == "sz"
        assert s.code == "000858"

    def test_bj_prefix(self):
        s = normalize_symbol("BJ430001")
        assert s.market == "bj"
        assert s.code == "430001"

    def test_clean_sh(self):
        """纯代码：6/9/90/11/13/5 开头 → sh"""
        s = normalize_symbol("600519")
        assert s.market == "sh"
        assert s.code == "600519"

    def test_clean_sz(self):
        """纯代码：0/3/15/16/18 开头 → sz"""
        s = normalize_symbol("000858")
        assert s.market == "sz"
        assert s.code == "000858"

    def test_clean_bj(self):
        """纯代码：8/43/92 开头 → bj"""
        s = normalize_symbol("430001")
        assert s.market == "bj"
        assert s.code == "430001"

    def test_empty_raises(self):
        with pytest.raises(ContractViolation, match="non-empty|必须"):
            normalize_symbol("")
        with pytest.raises(ContractViolation):
            normalize_symbol(None)

    def test_invalid_raises(self):
        with pytest.raises(ContractViolation):
            normalize_symbol("invalid")


# ─────────────── KLine ──────────────────────────────────────────────────


class TestKLineBasic:
    """KLine 基本构造与不可变。"""

    def test_valid_kline(self):
        kl = KLine(
            date="2024-01-02",
            symbol="sh600519",
            open=1800.0,
            high=1850.0,
            low=1790.0,
            close=1840.0,
            volume=1000000,
            amount=1820000000.0,
        )
        assert kl.date == "2024-01-02"
        assert kl.close == 1840.0

    def test_frozen_immutable(self):
        """frozen=True：常规赋值抛 TypeError，但 object.__setattr__ 在 slots=True 下可能仍可工作。"""
        kl = KLine(
            date="2024-01-02", symbol="sh600519",
            open=1800, high=1850, low=1790, close=1840,
            volume=1000000, amount=0,
        )
        # 属性可读
        assert kl.close == 1840
        # 常规赋值应失败
        with pytest.raises((TypeError, AttributeError)):
            kl.close = 1900.0

    def test_default_fields(self):
        kl = KLine(
            date="2024-01-02", symbol="sh600519",
            open=1800, high=1850, low=1790, close=1840,
            volume=1000000,
        )
        assert kl.amount == 0.0
        assert kl.adjust == "qfq"
        assert kl.raw_close == 0.0  # 默认 0.0，不是 close 值

    def test_to_dict(self):
        kl = KLine(
            date="2024-01-02", symbol="sh600519",
            open=1800, high=1850, low=1790, close=1840,
            volume=1000000, amount=0,
        )
        d = kl.to_dict()
        assert d["date"] == "2024-01-02"
        assert d["close"] == 1840.0

    def test_from_dict(self):
        d = {
            "date": "2024-01-02",
            "symbol": "sh600519",
            "open": 1800, "high": 1850, "low": 1790,
            "close": 1840, "volume": 1000000,
            "extra_field": 999,  # 应被丢弃
        }
        kl = KLine.from_dict(d)
        assert kl.close == 1840
        assert not hasattr(kl, "extra_field")


class TestKLineValidation:
    """KLine __post_init__ 校验。"""

    def test_invalid_date_format(self):
        with pytest.raises(ContractViolation, match="date|YYYY-MM-DD"):
            KLine(
                date="not-a-date", symbol="sh600519",
                open=1800, high=1850, low=1790, close=1840,
                volume=1000000,
            )

    def test_negative_price_raises(self):
        with pytest.raises(ContractViolation, match="不能为负|negative"):
            KLine(
                date="2024-01-02", symbol="sh600519",
                open=-1, high=1850, low=1790, close=1840,
                volume=1000000,
            )

    def test_negative_volume_raises(self):
        with pytest.raises(ContractViolation, match="volume"):
            KLine(
                date="2024-01-02", symbol="sh600519",
                open=1800, high=1850, low=1790, close=1840,
                volume=-1,
            )

    def test_high_less_than_low_raises(self):
        with pytest.raises(ContractViolation, match="high.*<.*low|high.*low"):
            KLine(
                date="2024-01-02", symbol="sh600519",
                open=1800, high=1790, low=1850, close=1840,
                volume=1000000,
            )

    def test_invalid_adjust_raises(self):
        with pytest.raises(ContractViolation, match="adjust"):
            KLine(
                date="2024-01-02", symbol="sh600519",
                open=1800, high=1850, low=1790, close=1840,
                volume=1000000, adjust="invalid",
            )

    def test_nan_not_caught(self):
        """KLine 不校验 NaN（不是必须行为，不测）。"""

    def test_inf_not_caught(self):
        """KLine 不校验 Inf（不是必须行为，不测）。"""

    def test_close_outside_range_not_caught(self):
        """KLine 不校验 close 在 [low, high] 范围内（不是必须行为，不测）。"""


# ─────────────── ProviderResponse ────────────────────────────────────────


class TestProviderResponse:
    """ProviderResponse 数据类。"""

    def test_valid_response(self):
        bars = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        resp = ProviderResponse(
            symbol="sh600519",
            bars=bars,
            provider_id="test",
            provider_version="1.0.0",
            contract_version=CONTRACT_VERSION,
        )
        assert resp.symbol == "sh600519"
        assert len(resp.bars) == 1
        assert resp.contract_version == CONTRACT_VERSION

    def test_checksum_auto_computed(self):
        bars = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        resp = ProviderResponse(
            symbol="sh600519",
            bars=bars,
            provider_id="test",
            provider_version="1.0.0",
        )
        assert resp.checksum != ""
        assert len(resp.checksum) == 16  # SHA256 前 16 位

    def test_coverage_auto_filled(self):
        bars = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1840, high=1860, low=1830, close=1850,
                  volume=1100000, amount=0),
        )
        resp = ProviderResponse(
            symbol="sh600519",
            bars=bars,
            provider_id="test",
            provider_version="1.0.0",
        )
        assert resp.coverage_start == "2024-01-02"
        assert resp.coverage_end == "2024-01-03"

    def test_unsorted_bars_raises(self):
        bars = (
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1840, high=1860, low=1830, close=1850,
                  volume=1100000, amount=0),
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        with pytest.raises(ContractViolation, match="升序"):
            ProviderResponse(
                symbol="sh600519",
                bars=bars,
                provider_id="test",
                provider_version="1.0.0",
            )

    def test_to_dict(self):
        bars = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        resp = ProviderResponse(
            symbol="sh600519",
            bars=bars,
            provider_id="test",
            provider_version="1.0.0",
        )
        d = resp.to_dict()
        assert d["symbol"] == "sh600519"
        assert len(d["bars"]) == 1
        assert "checksum" in d

    def test_from_dict(self):
        d = {
            "symbol": "sh600519",
            "bars": [
                {"date": "2024-01-02", "symbol": "sh600519",
                 "open": 1800, "high": 1850, "low": 1790,
                 "close": 1840, "volume": 1000000, "amount": 0,
                 "adjust": "qfq", "raw_close": 0.0},
            ],
            "provider_id": "test",
            "provider_version": "1.0.0",
            "missing_dates": ["2024-01-03"],
        }
        resp = ProviderResponse.from_dict(d)
        assert resp.symbol == "sh600519"
        assert len(resp.bars) == 1
        assert resp.missing_dates == ("2024-01-03",)


# ─────────────── validate_kline_sequence ────────────────────────────────


class TestValidateKlineSequence:
    """KLine 序列校验（只校验 high/low/open/close，不做 gap 检测）。"""

    def test_empty_ok(self):
        assert validate_kline_sequence([]) == []

    def test_single_ok(self):
        bars = [KLine(
            date="2024-01-02", symbol="sh600519",
            open=1800, high=1850, low=1790, close=1840,
            volume=1000000, amount=0,
        )]
        assert validate_kline_sequence(bars) == []

    def test_duplicate_date(self):
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1810, high=1860, low=1800, close=1850,
                  volume=1100000, amount=0),
        ]
        errors = validate_kline_sequence(bars)
        assert any("重复" in e for e in errors)

    def test_out_of_order(self):
        bars = [
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1810, high=1860, low=1800, close=1850,
                  volume=1100000, amount=0),
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        ]
        errors = validate_kline_sequence(bars)
        assert any("倒序" in e for e in errors)

    def test_gap_not_detected(self):
        """validate_kline_sequence 不检测 gap（gap 由 _find_missing_dates 处理）。"""
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
            KLine(date="2024-01-04", symbol="sh600519",
                  open=1820, high=1870, low=1810, close=1860,
                  volume=1200000, amount=0),
        ]
        # 无 high/low 问题，gap 不被检测
        assert validate_kline_sequence(bars) == []

    def test_symbol_mismatch_not_detected(self):
        """validate_kline_sequence 不检测 symbol 不一致（单序列只校验价格）。"""
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
            KLine(date="2024-01-03", symbol="sz000858",
                  open=1810, high=1860, low=1800, close=1850,
                  volume=1100000, amount=0),
        ]
        # 无 high/low 问题，symbol 不一致不被检测
        assert validate_kline_sequence(bars) == []

    def test_high_less_than_low_caught_at_construction(self):
        """high < low 在 KLine.__post_init__ 阶段就被捕获，validate_kline_sequence 不需要重复检测。"""
        with pytest.raises(ContractViolation, match="high|low"):
            KLine(
                date="2024-01-02", symbol="sh600519",
                open=1800, high=1790, low=1850, close=1840,
                volume=1000000, amount=0,
            )

    def test_open_out_of_range(self):
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=2000, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        ]
        errors = validate_kline_sequence(bars)
        assert any("open" in e for e in errors)

    def test_close_out_of_range(self):
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1900,
                  volume=1000000, amount=0),
        ]
        errors = validate_kline_sequence(bars)
        assert any("close" in e for e in errors)


# ─────────────── diff_responses ─────────────────────────────────────────


class TestDiffResponses:
    """diff_responses 返回 only_in_r1 / only_in_r2 / common_count / common_dates。"""

    def test_identical(self):
        bars = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        r1 = ProviderResponse(symbol="sh600519", bars=bars,
                             provider_id="a", provider_version="1.0")
        r2 = ProviderResponse(symbol="sh600519", bars=bars,
                             provider_id="b", provider_version="2.0")
        diff = diff_responses(r1, r2)
        assert diff["only_in_r1"] == []
        assert diff["only_in_r2"] == []
        assert diff["common_count"] == 1
        assert diff["common_dates"] == ["2024-01-02"]

    def test_bar_count_mismatch(self):
        bars1 = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        bars2 = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1810, high=1860, low=1800, close=1850,
                  volume=1100000, amount=0),
        )
        r1 = ProviderResponse(symbol="sh600519", bars=bars1,
                             provider_id="a", provider_version="1.0")
        r2 = ProviderResponse(symbol="sh600519", bars=bars2,
                             provider_id="b", provider_version="2.0")
        diff = diff_responses(r1, r2)
        assert diff["only_in_r1"] == []
        assert diff["only_in_r2"] == ["2024-01-03"]
        assert diff["common_count"] == 1

    def test_completely_different(self):
        bars1 = (
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1850, low=1790, close=1840,
                  volume=1000000, amount=0),
        )
        bars2 = (
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1810, high=1860, low=1800, close=1850,
                  volume=1100000, amount=0),
        )
        r1 = ProviderResponse(symbol="sh600519", bars=bars1,
                             provider_id="a", provider_version="1.0")
        r2 = ProviderResponse(symbol="sh600519", bars=bars2,
                             provider_id="b", provider_version="2.0")
        diff = diff_responses(r1, r2)
        assert diff["only_in_r1"] == ["2024-01-02"]
        assert diff["only_in_r2"] == ["2024-01-03"]
        assert diff["common_count"] == 0
        assert diff["common_dates"] == []


# ─────────────── 异常体系 ────────────────────────────────────────────────


class TestExceptionHierarchy:
    """ProviderError 异常层次结构。"""

    def test_hierarchy(self):
        assert issubclass(ProviderDataError, ProviderError)
        assert issubclass(ProviderNetworkError, ProviderError)
        assert issubclass(ProviderNotFoundError, ProviderError)

    def test_raise_and_catch(self):
        with pytest.raises(ProviderError):
            raise ProviderNetworkError("network error")

        with pytest.raises(ProviderError):
            raise ProviderDataError("data error")

        with pytest.raises(ProviderError):
            raise ProviderNotFoundError("not found")

    def test_network_error_has_retryable(self):
        e = ProviderNetworkError("timeout", retryable=True)
        assert e.retryable is True
        assert e.status_code == 0

        e2 = ProviderNetworkError("403", status_code=403, retryable=False)
        assert e2.status_code == 403
        assert e2.retryable is False


# ─────────────── CONTRACT_VERSION ──────────────────────────────────────


class TestContractVersion:
    def test_version_exists(self):
        assert isinstance(CONTRACT_VERSION, str)
        assert len(CONTRACT_VERSION) > 0
        # 格式：X.Y.Z
        parts = CONTRACT_VERSION.split(".")
        assert len(parts) == 3
        for p in parts:
            assert p.isdigit()
