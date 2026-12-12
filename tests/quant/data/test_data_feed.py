"""DataFeed 多源回退测试（此前 28.6% 覆盖）。

用 stub provider 驱动，不触网。覆盖：主源成功、回退、全失败、空数据重试、
熔断跳过、缓存命中与关闭、交易日过滤、无可用 provider。
"""
from __future__ import annotations

import pytest

from quant.data.providers.base import ProviderRequest, ProviderResult
from quant.data.providers.feed import DataFeed, FeedConfig


def _bars(dates=("2024-01-02", "2024-01-03")):
    return [{"date": d, "open": 1.0, "high": 1.1, "low": 0.9,
             "close": 1.0, "volume": 100.0} for d in dates]


def _result(bars):
    return ProviderResult(
        bars=list(bars),
        request=ProviderRequest(
            provider_id="stub", provider_version="1", request_time="t",
            response_time="t", coverage="c", source="stub", records=len(bars)),
    )


class _Stub:
    """最小 provider：按脚本返回数据 / 空 / 抛错。"""

    adjust = "qfq"

    def __init__(self, provider_id, bars=None, error=None, empty_rounds=0):
        self._id = provider_id
        self._bars = list(bars) if bars is not None else []
        self._error = error
        self._empty_rounds = empty_rounds
        self.calls = 0

    @property
    def provider_id(self):
        return self._id

    def fetch(self, code, start, end, period="1d"):
        self.calls += 1
        if self._error is not None:
            raise self._error
        if self.calls <= self._empty_rounds:
            return _result([])
        return _result(self._bars)


def _feed(providers, **cfg):
    """构造一个只含给定 stub 的 feed（providers=() 避免创建真实 provider）。"""
    options = {"retry_delay": 0.0, "cache_ttl_sec": 0,
                   "enable_holiday_filter": False}
    options.update(cfg)
    feed = DataFeed(FeedConfig(providers=(), **options))
    feed._providers = list(providers)
    return feed


class TestPrimaryPath:
    def test_primary_success(self):
        p = _Stub("p1", bars=_bars())
        result = _feed([p]).get_klines("600519", "2024-01-01", "2024-01-31")
        assert result.ok
        assert result.provider == "p1"
        assert result.attempts == 1
        assert result.fallback_used is False
        assert p.calls == 1

    def test_no_providers_reports_error(self):
        result = _feed([]).get_klines("600519", "2024-01-01", "2024-01-31")
        assert not result.ok
        assert result.attempts == 0
        assert "无可用 provider" in (result.error or "")


class TestFallback:
    def test_falls_back_to_second_provider(self):
        bad = _Stub("p1", error=RuntimeError("down"))
        good = _Stub("p2", bars=_bars())
        result = _feed([bad, good]).get_klines(
            "600519", "2024-01-01", "2024-01-31")
        assert result.ok
        assert result.provider == "p2"
        assert result.fallback_used is True
        assert result.attempts == 2

    def test_all_providers_fail_reports_last_error(self):
        a = _Stub("p1", error=RuntimeError("first"))
        b = _Stub("p2", error=ValueError("second"))
        result = _feed([a, b]).get_klines("600519", "2024-01-01", "2024-01-31")
        assert not result.ok
        assert "second" in (result.error or "")
        assert result.provider == ""
        assert result.attempts == 2

    def test_empty_bars_fall_back_without_error(self):
        empty = _Stub("p1", bars=[])
        good = _Stub("p2", bars=_bars())
        result = _feed([empty, good]).get_klines(
            "600519", "2024-01-01", "2024-01-31")
        assert result.provider == "p2"

    def test_empty_then_data_within_same_provider(self):
        # 空数据会在同一个 provider 上重试，而不是立刻放弃
        p = _Stub("p1", bars=_bars(), empty_rounds=1)
        result = _feed([p], max_retries=2).get_klines(
            "600519", "2024-01-01", "2024-01-31")
        assert result.ok
        assert p.calls == 2


class TestCircuitBreaker:
    def test_open_circuit_is_skipped(self):
        flaky = _Stub("p1", error=RuntimeError("down"))
        good = _Stub("p2", bars=_bars())
        feed = _feed([flaky, good], max_retries=0)
        # 连续失败让 p1 熔断
        for _ in range(5):
            feed.get_klines("600519", "2024-01-01", "2024-01-31")
        before = flaky.calls
        result = feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert result.provider == "p2"
        assert flaky.calls == before, "熔断后不应再调用该 provider"


class TestCache:
    def test_cache_hit_avoids_second_call(self):
        p = _Stub("p1", bars=_bars())
        feed = _feed([p], cache_ttl_sec=60)
        feed.get_klines("600519", "2024-01-01", "2024-01-31")
        feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert p.calls == 1

    def test_cache_is_keyed_by_period(self):
        p = _Stub("p1", bars=_bars())
        feed = _feed([p], cache_ttl_sec=60)
        feed.get_klines("600519", "2024-01-01", "2024-01-31", period="1d")
        feed.get_klines("600519", "2024-01-01", "2024-01-31", period="5m")
        assert p.calls == 2

    def test_cache_disabled_when_ttl_zero(self):
        p = _Stub("p1", bars=_bars())
        feed = _feed([p], cache_ttl_sec=0)
        feed.get_klines("600519", "2024-01-01", "2024-01-31")
        feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert p.calls == 2

    def test_cached_bars_are_copies(self):
        p = _Stub("p1", bars=_bars())
        feed = _feed([p], cache_ttl_sec=60)
        first = feed.get_klines("600519", "2024-01-01", "2024-01-31")
        first.bars[0]["close"] = 999.0
        second = feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert second.bars[0]["close"] == 1.0


class TestHolidayFilter:
    def test_weekend_bars_are_dropped_when_enabled(self):
        # 2024-01-06 是周六
        p = _Stub("p1", bars=_bars(("2024-01-02", "2024-01-06")))
        feed = _feed([p], enable_holiday_filter=True)
        result = feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert [b["date"] for b in result.bars] == ["2024-01-02"]

    def test_filter_disabled_keeps_everything(self):
        p = _Stub("p1", bars=_bars(("2024-01-02", "2024-01-06")))
        feed = _feed([p], enable_holiday_filter=False)
        result = feed.get_klines("600519", "2024-01-01", "2024-01-31")
        assert len(result.bars) == 2


class TestAdjustConsistency:
    def test_mixed_adjust_raises(self):
        a = _Stub("p1", bars=_bars())
        a.adjust = "qfq"
        b = _Stub("p2", bars=_bars())
        b.adjust = "hfq"
        with pytest.raises(ValueError, match="inconsistent adjust"):
            _feed([a, b])._validate_adjust_consistency()
