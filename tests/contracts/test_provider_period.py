"""P2 Task1：Provider period 参数契约（全程无真实网络，monkeypatch 底层）。"""
import json
import sys
import types

import pytest

import quant.data.provider as provider_mod
from quant.data.provider import (
    AkshareProvider,
    CachedProvider,
    CsvProvider,
    DataFeed,
    DataProvider,
    FeedConfig,
    TencentProvider,
    TushareProvider,
)

# ── 工具 ──────────────────────────────────────────────────────────────────────

class _FakeDF:
    """最小 DataFrame 替身：仅支持 iterrows 与 len。"""
    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def iterrows(self):
        yield from enumerate(self._rows)

    def to_dict(self, orient):
        assert orient == "records"
        return list(self._rows)


def _fake_resp(payload: bytes):
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return payload
    return _Resp()


# ── Tencent ───────────────────────────────────────────────────────────────────

def test_tencent_default_period_matches_current_call(monkeypatch):
    """默认 period="1d" 时底层调用与现网逐字节等价：tencent_klines(code, start, end)。"""
    calls = []

    def fake_klines(code, start, end):
        calls.append((code, start, end))
        return [{"date": "2026-09-15", "open": 1.0, "close": 2.0,
                 "high": 3.0, "low": 0.5, "volume": 100.0}]

    monkeypatch.setattr(provider_mod._core, "tencent_klines", fake_klines)
    res = TencentProvider().fetch("sh600519", "2026-09-01", "2026-09-15")
    assert calls == [("sh600519", "2026-09-01", "2026-09-15")]
    assert res.bars[0]["date"] == "2026-09-15"
    assert "datetime" not in res.bars[0]


def test_tencent_intraday_url_and_datetime(monkeypatch):
    """period="5m" 时 URL 周期段为 m5，分钟 bar 补 datetime 键。"""
    seen_urls = []
    payload = json.dumps({
        "data": {
            "sh600519": {
                "m5": [
                    ["202609150935", "1700", "1701", "1702", "1699", "500"],
                ],
            },
        },
    }).encode()

    def fake_urlopen(req, timeout=0):
        seen_urls.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _fake_resp(payload)

    monkeypatch.setattr(provider_mod._core, "urlopen", fake_urlopen)
    res = TencentProvider().fetch("sh600519", "2026-09-15", "2026-09-15",
                                  period="5m")
    assert seen_urls, "未发出任何请求"
    assert ",m5," in seen_urls[0], seen_urls[0]
    assert res.bars[0]["date"] == "2026-09-15"
    assert res.bars[0]["datetime"] == "2026-09-15 09:35"


# ── Akshare ───────────────────────────────────────────────────────────────────

def _install_fake_akshare(monkeypatch, daily_kw, min_kw, min_rows):
    fake_ak = types.ModuleType("akshare")

    def stock_zh_a_hist(**kwargs):
        daily_kw.update(kwargs)
        return _FakeDF([{
            "日期": "2026-09-15", "开盘": 1.0, "收盘": 2.0,
            "最高": 3.0, "最低": 0.5, "成交量": 100.0,
        }])

    def stock_zh_a_hist_min_em(**kwargs):
        min_kw.update(kwargs)
        return _FakeDF(min_rows)

    fake_ak.stock_zh_a_hist = stock_zh_a_hist
    fake_ak.stock_zh_a_hist_min_em = stock_zh_a_hist_min_em
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)
    return fake_ak


def test_akshare_daily_default_unchanged(monkeypatch):
    daily_kw, min_kw = {}, {}
    _install_fake_akshare(monkeypatch, daily_kw, min_kw, [])
    res = AkshareProvider().fetch("sh600519", "2026-09-01", "2026-09-15")
    assert daily_kw.get("period") == "daily"
    assert daily_kw.get("symbol") == "600519"
    assert min_kw == {}
    assert res.bars[0]["date"] == "2026-09-15"


def test_akshare_intraday_uses_min_em(monkeypatch):
    daily_kw, min_kw = {}, {}
    _install_fake_akshare(monkeypatch, daily_kw, min_kw, [{
        "时间": "2026-09-15 09:35:00", "开盘": 1.0, "收盘": 2.0,
        "最高": 3.0, "最低": 0.5, "成交量": 100.0,
    }])
    res = AkshareProvider().fetch("sh600519", "2026-09-15", "2026-09-15",
                                  period="5m")
    assert daily_kw == {}
    assert min_kw.get("period") == "5"
    assert res.bars[0]["date"] == "2026-09-15"
    assert res.bars[0]["datetime"] == "2026-09-15 09:35"


# ── Tushare ───────────────────────────────────────────────────────────────────

def test_tushare_intraday_raises():
    with pytest.raises(ValueError, match="分钟"):
        TushareProvider().fetch("sh600519", "2026-09-15", "2026-09-15",
                                period="5m")


# ── CachedProvider：缓存键含 period ─────────────────────────────────────────

class _CountingProvider(DataProvider):
    @property
    def provider_id(self):
        return "counting"

    def __init__(self):
        super().__init__()
        self.calls = []

    def fetch(self, code: str, start: str, end: str,
              period: str = "1d") -> "object":
        self.calls.append(period)
        bars = [{"date": "2026-09-15", "close": float(len(self.calls))}]
        return provider_mod.ProviderResult(
            bars=bars,
            request=provider_mod.ProviderRequest(
                provider_id=self.provider_id, provider_version="1",
                request_time="", response_time="", coverage="",
                source="fake", records=1),
        )


def test_cached_provider_cache_key_includes_period():
    p = _CountingProvider()
    cp = CachedProvider(p, ttl_seconds=3600)
    r1 = cp.fetch("sh600519", "2026-09-01", "2026-09-15")
    r2 = cp.fetch("sh600519", "2026-09-01", "2026-09-15", period="5m")
    r3 = cp.fetch("sh600519", "2026-09-01", "2026-09-15")  # 命中 1d 缓存
    assert p.calls == ["1d", "5m"]
    assert r3.bars == r1.bars
    assert r2.bars != r1.bars


# ── CsvProvider：period 透传到 SnapshotLoader ──────────────────────────────

def _make_snapshot_src(tmp_path):
    src = tmp_path / "src"
    (src / "market").mkdir(parents=True)
    (src / "market" / "daily.csv").write_text(
        "date,open,close,high,low,volume\n"
        "2026-09-15,1,2,3,0.5,100\n",
        encoding="utf-8")
    (src / "market" / "5m.csv").write_text(
        "date,datetime,open,close,high,low,volume\n"
        "2026-09-15,2026-09-15 09:35,1,2,3,0.5,100\n",
        encoding="utf-8")
    return src


def test_csv_provider_period_passthrough(tmp_path, monkeypatch):
    from quant.data.snapshot import SnapshotManager
    src = _make_snapshot_src(tmp_path)
    snap_root = tmp_path / "snaps"
    SnapshotManager(root=snap_root).create(
        snapshot_id="SNAP-P2-01", source_dir=src, dataset_name="t")
    p = CsvProvider(snapshot_root=snap_root)
    r_daily = p.fetch("any", "2026-09-01", "2026-09-30")
    r_min = p.fetch("any", "2026-09-01", "2026-09-30", period="5m")
    assert r_daily.bars[0]["date"] == "2026-09-15"
    assert r_min.bars[0]["datetime"] == "2026-09-15 09:35"


# ── DataFeed：period 透传 ───────────────────────────────────────────────────

def test_datafeed_get_klines_passes_period():
    p = _CountingProvider()
    feed = DataFeed(config=FeedConfig(providers=(), enable_holiday_filter=False))
    feed._providers = [p]
    feed.get_klines("sh600519", "2026-09-15", "2026-09-15", period="5m")
    assert p.calls == ["5m"]


def test_fetch_klines_passes_period(monkeypatch):
    p = _CountingProvider()
    feed = DataFeed(config=FeedConfig(providers=(), enable_holiday_filter=False))
    feed._providers = [p]
    provider_mod.fetch_klines("sh600519", "2026-09-15", "2026-09-15",
                              feed=feed, period="5m")
    assert p.calls == ["5m"]
