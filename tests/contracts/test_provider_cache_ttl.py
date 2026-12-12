from quant.data.provider import (
    CachedProvider,
    DataProvider,
    ProviderRequest,
    ProviderResult,
    create_provider,
)


class _Stub(DataProvider):
    def __init__(self):
        self.calls = 0

    @property
    def provider_id(self):
        return "stub"

    def fetch(self, code, start, end, period="1d"):
        self.calls += 1
        req = ProviderRequest("stub", "1.0", "", "", f"{code} {start}~{end}", "stub", 1)
        return ProviderResult(bars=[{"date": start, "close": 1.0}], request=req)


def test_cache_respects_ttl_expiry():
    stub = _Stub()
    c = CachedProvider(stub, ttl_seconds=0)   # TTL=0 应立即过期
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "TTL 已过期却仍然命中缓存"


def test_cache_hits_within_ttl():
    stub = _Stub()
    c = CachedProvider(stub, ttl_seconds=3600)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1


def test_factory_cached_wraps_delegate():
    p = create_provider("cached", cache_ttl=60)
    assert isinstance(p, CachedProvider)
    assert p.provider_id.startswith("cached_")


def test_cache_hit_refreshes_request_time():
    """缓存命中时应重写 request_time/response_time，避免 snapshot manifest 记录陈旧时间。"""
    stub = _Stub()
    c = CachedProvider(stub, ttl_seconds=3600)
    first = c.fetch("sh600519", "2024-01-01", "2024-06-01")
    second = c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert second.request.request_time != "", "命中缓存时未写入本次请求时间"
    assert second.request.response_time != "", "命中缓存时未写入本次响应时间"
    assert first.request.request_time == "", "原始取数的时间戳不应被缓存命中路径改写"
