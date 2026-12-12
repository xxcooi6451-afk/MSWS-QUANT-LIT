"""FeedConfig.min_interval_sec 贯通契约测试（P1 Task 5）。

与 test_provider_throttle.py 区分：本文件验证 FeedConfig -> DataFeed -> 各 Provider
的限流贯通链路；使用仅注入相关模块的 fake clock，零网络。
"""
import sys
import types

import pytest

from quant.data import provider as provider_mod
from quant.data.provider import DataFeed, FeedConfig
from quant.data.providers import feed as feed_mod


class _FakeDf:
    """模拟 akshare 返回的 DataFrame（records 转换协议足够即可）。"""

    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def to_dict(self, orient):
        assert orient == "records"
        return self._rows

    def iterrows(self):
        yield from enumerate(self._rows)


def _one_bar_rows():
    return [{
        "日期": "2024-03-04",  # 周一，交易日
        "开盘": 1.0,
        "收盘": 2.0,
        "最高": 3.0,
        "最低": 0.5,
        "成交量": 100,
    }]


class _FakeAk:
    """假 akshare 模块，可注入失败序列。"""

    def __init__(self, fail_times=0):
        self.calls = 0
        self._fail_times = fail_times

    def stock_zh_a_hist(self, **kwargs):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("模拟 akshare 网络故障")
        return _FakeDf(_one_bar_rows())


@pytest.fixture
def fake_clock(monkeypatch):
    state = {"now": 0.0, "sleeps": []}

    def _monotonic():
        return state["now"]

    def _sleep(sec):
        state["sleeps"].append(sec)
        state["now"] += sec

    clock = types.SimpleNamespace(
        monotonic=_monotonic, perf_counter=_monotonic, sleep=_sleep
    )
    # Replace module-local references instead of mutating the global time module;
    # otherwise, threads leaked by earlier tests can append to this fixture.
    monkeypatch.setattr(provider_mod, "time", clock)
    monkeypatch.setattr(feed_mod, "time", clock)
    return state


def _make_feed(monkeypatch, fake_ak, min_interval_sec):
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)
    cfg = FeedConfig(
        providers=("akshare",),
        min_interval_sec=min_interval_sec,
        enable_holiday_filter=True,
        # 限流贯通链路契约：关闭结果缓存，确保每次调用真实触达 provider
        # （缓存命中会绕过 provider 与限流层，属 test_feed_cache.py 的职责）
        cache_ttl_sec=0,
    )
    return DataFeed(cfg)


def test_feed_zero_interval_no_sleep(monkeypatch, fake_clock):
    """min_interval_sec=0（默认关闭）：多次调用无任何 sleep。"""
    fake_ak = _FakeAk()
    feed = _make_feed(monkeypatch, fake_ak, 0.0)
    assert feed.list_providers() == ["akshare"]

    for _ in range(3):
        r = feed.get_klines("sh600519", "2024-03-01", "2024-03-05")
        assert r.ok

    assert fake_clock["sleeps"] == []
    assert fake_ak.calls == 3


def test_feed_interval_throttles_second_call(monkeypatch, fake_clock):
    """min_interval_sec=1.0：两次相邻调用触发一次 sleep。"""
    fake_ak = _FakeAk()
    feed = _make_feed(monkeypatch, fake_ak, 1.0)

    r1 = feed.get_klines("sh600519", "2024-03-01", "2024-03-05")
    r2 = feed.get_klines("sh600519", "2024-03-01", "2024-03-05")
    assert r1.ok and r2.ok

    assert fake_clock["sleeps"] == [pytest.approx(1.0)]
    assert fake_ak.calls == 2


def test_feed_retry_also_respects_interval(monkeypatch, fake_clock):
    """重试场景：首次 fetch 抛异常，第二次调用前同样遵守 min_interval。"""
    fake_ak = _FakeAk(fail_times=1)
    feed = _make_feed(monkeypatch, fake_ak, 1.0)

    r = feed.get_klines("sh600519", "2024-03-01", "2024-03-05")
    assert r.ok
    assert fake_ak.calls == 2
    # 第二次（重试）fetch 前被限流一次
    assert fake_clock["sleeps"] == [pytest.approx(1.0)]
