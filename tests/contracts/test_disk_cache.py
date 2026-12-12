import tempfile

from quant.data.disk_cache import DiskCachedProvider
from quant.data.provider import DataProvider, ProviderRequest, ProviderResult


class _Stub(DataProvider):
    def __init__(self):
        self.calls = 0

    @property
    def provider_id(self):
        return "stubdisk"

    def fetch(self, code, start, end, *, period="1d"):
        self.calls += 1
        req = ProviderRequest("stubdisk", "1.0", "", "", f"{code} {start}~{end}", "stubdisk", 1)
        return ProviderResult(bars=[{"date": start, "close": 1.0, "period": period}], request=req)


def test_disk_cache_persists_across_instances(tmp_path):
    stub = _Stub()
    c1 = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    c1.fetch("sh600519", "2024-01-01", "2024-06-01")
    c2 = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    r = c2.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1, "全新实例未命中磁盘缓存"
    assert r.bars == [{"date": "2024-01-01", "close": 1.0, "period": "1d"}]
    assert r.request["coverage"] == "sh600519 2024-01-01~2024-06-01"


def test_disk_cache_ttl_zero_expires(tmp_path):
    stub = _Stub()
    c = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=0)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "TTL=0 应立即过期重新拉取"


def test_disk_cache_corrupt_file_falls_back(tmp_path):
    stub = _Stub()
    c = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    files[0].write_text("{broken json", encoding="utf-8")
    r = c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "损坏缓存应回退重拉"
    assert r.bars == [{"date": "2024-01-01", "close": 1.0, "period": "1d"}]


class _EmptyStub(DataProvider):
    def __init__(self):
        self.calls = 0

    @property
    def provider_id(self):
        return "stitempty"

    def fetch(self, code, start, end, *, period="1d"):
        self.calls += 1
        req = ProviderRequest("stitempty", "1.0", "", "", f"{code} {start}~{end}", "stitempty", 0)
        return ProviderResult(bars=[], request=req)


def test_disk_cache_empty_bars_not_persisted(tmp_path):
    stub = _EmptyStub()
    c = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert list(tmp_path.iterdir()) == [], "空 bars 不应落盘"
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "空 bars 未缓存，二次 fetch 应再次回源"


def test_disk_cache_missing_keys_self_heals(tmp_path):
    import json as _json

    stub = _Stub()
    c = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    key = "stubdisk|sh600519|2024-01-01|2024-06-01|1d"
    path = c._path_for(key)
    path.write_text(_json.dumps({"cached_at": 1.0, "request": {}}), encoding="utf-8")
    r = c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1, "缺字段缓存应自恢复重拉"
    entry = _json.loads(path.read_text(encoding="utf-8"))
    assert {"cached_at", "bars", "request"} <= set(entry), "重拉后应重写为完整缓存"
    assert r.bars == [{"date": "2024-01-01", "close": 1.0, "period": "1d"}]


def test_disk_cache_period_isolation(tmp_path):
    stub = _Stub()
    c = DiskCachedProvider(stub, cache_dir=tmp_path, ttl_seconds=3600)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 1
    r_min = c.fetch("sh600519", "2024-01-01", "2024-06-01", period="5m")
    assert stub.calls == 2, "不同 period 不应命中同一缓存"
    assert r_min.bars[0]["period"] == "5m"
    c.fetch("sh600519", "2024-01-01", "2024-06-01", period="5m")
    assert stub.calls == 2, "同 period 二次请求应命中缓存"
    r_day = c.fetch("sh600519", "2024-01-01", "2024-06-01")
    assert stub.calls == 2, "日线请求应仍命中首次缓存"
    assert r_day.bars[0]["period"] == "1d"


def test_disk_cache_private_temp_file_is_cleaned_on_write_failure(
        tmp_path, monkeypatch):
    from pathlib import Path
    created = []
    mkstemp_calls = []
    real_mkstemp = tempfile.mkstemp

    def tracked_mkstemp(*args, **kwargs):
        mkstemp_calls.append((args, kwargs))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr("tempfile.mkstemp", tracked_mkstemp)

    def fail_replace(src, dst):
        created.append(Path(src))
        raise OSError("replace failed")

    monkeypatch.setattr("quant.data.disk_cache.os.replace", fail_replace)
    c = DiskCachedProvider(_Stub(), cache_dir=tmp_path, ttl_seconds=3600)
    c.fetch("sh600519", "2024-01-01", "2024-06-01")

    assert mkstemp_calls, "DiskCache 必须用 tempfile.mkstemp 创建私有临时文件"
    assert created, "DiskCache 应先写入私有临时文件"
    assert created[0].suffix == ".tmp"
    assert created[0].name != "cb.json.tmp"
    assert all(not path.exists() for path in created)
