from quant.common.metrics import get_metrics
from quant.data.provider import (
    DataFeed,
    DataProvider,
    FeedConfig,
    ProviderRequest,
    ProviderResult,
)


class _CountingProvider(DataProvider):
    def __init__(self, bars):
        super().__init__()
        self._bars = bars
        self.calls = 0

    @property
    def provider_id(self):
        return "counting"

    def fetch(self, code, start, end, *, period="1d"):
        self.calls += 1
        req = ProviderRequest("counting", "1.0", "", "", f"{code} {start}~{end}", "counting", 1)
        return ProviderResult(bars=list(self._bars), request=req)


def _make_feed(provider, cache_ttl=60, max_retries=0):
    feed = DataFeed.__new__(DataFeed)
    feed.config = FeedConfig(providers=(), max_retries=max_retries,
                             enable_holiday_filter=False,
                             cache_ttl_sec=cache_ttl)
    feed._providers = [provider]
    feed._result_cache = {}
    return feed


_BARS = [{"date": "2024-01-02", "close": 1.0}]


def test_second_call_served_from_cache():
    stub = _CountingProvider(_BARS)
    feed = _make_feed(stub)
    r1 = feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    r2 = feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1, "TTL 内重复请求应命中进程内缓存"
    assert r2.bars == r1.bars and r2.provider == "counting"


def test_cache_key_includes_period():
    stub = _CountingProvider(_BARS)
    feed = _make_feed(stub)
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01", period="5m")
    assert stub.calls == 2, "不同 period 不应共享缓存"


def test_cache_disabled_with_zero_ttl():
    stub = _CountingProvider(_BARS)
    feed = _make_feed(stub, cache_ttl=0)
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "TTL<=0 应完全关闭缓存"


def test_failed_fetch_is_not_cached():
    stub = _CountingProvider([])
    feed = _make_feed(stub, cache_ttl=3600, max_retries=0)
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    feed.get_klines("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "失败结果不应写入缓存，避免瞬时故障被固化"


def test_cache_hit_miss_metrics():
    stub = _CountingProvider(_BARS)
    feed = _make_feed(stub)
    m = get_metrics()
    before = m.snapshot()["counters"].get("feed.cache.hit", 0)
    feed.get_klines("sz000001", "2024-01-01", "2024-06-01")
    feed.get_klines("sz000001", "2024-01-01", "2024-06-01")
    after_hit = m.snapshot()["counters"].get("feed.cache.hit", 0)
    assert after_hit == before + 1, "命中应累计 feed.cache.hit"
    assert m.snapshot()["counters"].get("feed.cache.miss", 0) >= 1
