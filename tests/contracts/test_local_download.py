"""quant 本地下载 + 无偏差核验（tests/contracts/test_local_download.py）。

覆盖 download_and_verify：落盘可迁移快照、交易日完整性、离线回测可读、
幂等与 force、校验和。
全部注入 stub feed，不联网；非交叉核验用例以 crosscheck_size=0 关闭抽查，
避免默认路径误建真实独立数据源。
"""
from __future__ import annotations

import datetime

import pytest

from quant.data.local_download import (
    DEFAULT_DOWNLOAD_CONFIG,
    DownloadConfig,
    _crosscheck,
    _drop_auction_bars,
    download_and_verify,
)
from quant.data.provider import FetchResult
from quant.data.snapshot import SnapshotError, SnapshotLoader
from quant.store.trade_calendar import DEFAULT_CN_CALENDAR

START = "2026-01-05"
END = "2026-01-16"


def _trade_days(start, end, calendar=DEFAULT_CN_CALENDAR):
    d = datetime.date.fromisoformat(start)
    d1 = datetime.date.fromisoformat(end)
    out = []
    while d <= d1:
        if calendar.is_trading_day(d):
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def _bars(dates, base=100.0):
    return [
        {
            "date": ds,
            "open": round(base + i - 1, 2),
            "close": round(base + i, 2),
            "high": round(base + i + 1, 2),
            "low": round(base + i - 2, 2),
            "volume": 1_000_000 + i,
        }
        for i, ds in enumerate(dates)
    ]


def _minute_bars(dates, base=100.0, bars_per_day=1):
    """分钟线 stub：每个交易日产出 bars_per_day 根 15m bar。"""
    out = []
    i = 0
    for ds in dates:
        for k in range(bars_per_day):
            ts = f"{ds} 10:{k:02d}"
            out.append({
                "date": ds,
                "datetime": ts,
                "open": round(base + i - 1, 2),
                "close": round(base + i, 2),
                "high": round(base + i + 1, 2),
                "low": round(base + i - 2, 2),
                "volume": 1_000_000 + i,
            })
            i += 1
    return out


def _minute_bars_with_auction(dates, base=100.0, per_day=3):
    """分钟线 stub：每个交易日先一根 09:30 全等值"集合竞价扁 bar"，再 per_day-1 根常规 bar。"""
    out = []
    i = 0
    for _k, ds in enumerate(dates):
        auction = {
            "date": ds,
            "datetime": f"{ds} 09:30",
            "open": base,
            "close": base,
            "high": base,
            "low": base,
            "volume": 1000,
        }
        out.append(auction)
        for m in range(1, per_day):
            ts = f"{ds} 10:{m:02d}"
            out.append({
                "date": ds,
                "datetime": ts,
                "open": round(base + i, 2),
                "close": round(base + i + 1, 2),
                "high": round(base + i + 2, 2),
                "low": round(base + i - 1, 2),
                "volume": 1_000_000 + i,
            })
            i += 1
    return out


class StubFeed:
    def __init__(self, bars, provider="rds_promax"):
        self._bars = bars
        self._provider = provider

    def get_klines(self, code, start, end, period="1d"):
        return FetchResult(bars=self._bars, provider=self._provider,
                           fallback_used=False, attempts=1)


class DropDaysFeed:
    """跨查源 stub：按单日区间返回 bars，但可指定若干整日返回空（模拟上游抖动）。"""

    def __init__(self, bars, provider="rds_promax", drop_days=()):
        self._bars = bars
        self._provider = provider
        self._drop = set(drop_days)

    def get_klines(self, code, start, end, period="1d"):
        bars = [b for b in self._bars if start <= b["date"] <= end
                and b["date"] not in self._drop]
        return FetchResult(bars=bars, provider=self._provider,
                           fallback_used=False, attempts=1)


def test_download_full_creates_portable_snapshot_and_reads_back(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root, feed=StubFeed(_bars(days)),
        crosscheck_size=0)

    assert report["completeness"]["ok"] is True
    assert report["checksum_verified"] is True
    assert report["delivered"]["provider"] == "rds_promax"
    assert report["delivered"]["records"] == len(days)

    snap_dir = root / report["snapshot_id"]
    assert (snap_dir / "manifest.json").exists()
    assert (snap_dir / "market" / "daily.csv").exists()
    assert (snap_dir / "checksum.sha256").exists()

    loader = SnapshotLoader(root=root)
    loaded = loader.load_market_data(report["snapshot_id"])
    assert len(loaded) == len(days)
    assert loaded[0]["date"] == days[0]


def test_download_detects_missing_trading_day(tmp_path):
    days = _trade_days(START, END)
    dropped = days[3]
    bars = _bars([d for d in days if d != dropped])
    root = tmp_path / "snaps"

    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root, feed=StubFeed(bars),
        crosscheck_size=0)

    assert report["completeness"]["ok"] is False
    assert dropped in report["completeness"]["missing"]
    assert report["delivered"]["records"] == len(days) - 1


def test_duplicate_snapshot_id_raises_and_force_overwrites(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    download_and_verify("sh600519", START, END,
                        snapshot_root=root, feed=StubFeed(_bars(days)),
                        crosscheck_size=0)

    with pytest.raises(SnapshotError):
        download_and_verify("sh600519", START, END,
                            snapshot_root=root, feed=StubFeed(_bars(days)),
                            crosscheck_size=0)

    r2 = download_and_verify("sh600519", START, END, snapshot_root=root,
                             feed=StubFeed(_bars(days)), force=True,
                             crosscheck_size=0)
    assert r2["completeness"]["ok"] is True


def test_no_data_raises(tmp_path):
    root = tmp_path / "snaps"
    with pytest.raises(SnapshotError):
        download_and_verify("sh600519", START, END,
                            snapshot_root=root, feed=StubFeed([]))


# ── 分钟线 ──────────────────────────────────────────────────────────────────

def _assert_loaded_min(start, end, period, bars, tmp_path):
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", start, end, period=period, snapshot_root=root,
        feed=StubFeed(bars, provider="rds"), crosscheck_size=0)
    assert report["request"]["period"] == period
    assert report["completeness"]["ok"] is True
    assert report["delivered"]["records"] == len(bars)

    snap_dir = root / report["snapshot_id"]
    # 分钟线应写入 market/{granularity}.csv
    assert (snap_dir / "market" / f"{period}.csv").exists()
    assert not (snap_dir / "market" / "daily.csv").exists()

    loader = SnapshotLoader(root=root)
    loaded = loader.load_market_data(report["snapshot_id"], granularity=period)
    assert len(loaded) == len(bars)
    # 分钟线回读需带 datetime 列
    assert "datetime" in loaded[0]
    assert loaded[0]["datetime"] == bars[0]["datetime"]
    assert loaded[0]["date"] == bars[0]["datetime"][:10]
    return report


def test_minute_line_writes_granularity_csv_and_reads_back(tmp_path):
    days = _trade_days(START, END)
    _assert_loaded_min(START, END, "15m", _minute_bars(days), tmp_path)


def test_minute_line_multiple_bars_per_day(tmp_path):
    days = _trade_days(START, END)
    _assert_loaded_min(START, END, "30m", _minute_bars(days, bars_per_day=2),
                       tmp_path)


# ── 抽样交叉抽查核验 ─────────────────────────────────────────────────────────

def test_crosscheck_matching_source_ok(tmp_path):
    days = _trade_days(START, END)
    bars = _bars(days)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(bars, provider="rds"),
        crosscheck_feed=StubFeed(_bars(days), provider="rds_promax"))

    cc = report["crosscheck"]
    assert cc["enabled"] is True
    assert cc["independent"] is True
    assert cc["ok"] is True
    assert cc["mismatch_count"] == 0
    assert cc["checked_bars"] > 0


def test_crosscheck_detects_deviation(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    alt = _bars(days)
    # 篡改某根 close，制造偏差
    alt[-1]["close"] = alt[-1]["close"] + 10.0
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=StubFeed(alt, provider="rds_promax"))

    cc = report["crosscheck"]
    assert cc["independent"] is True
    assert cc["ok"] is False
    assert cc["mismatch_count"] > 0
    assert any(m.get("field") == "close" for m in cc["mismatches"])


def test_crosscheck_disabled_when_size_zero(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_size=0)

    cc = report["crosscheck"]
    assert cc["enabled"] is False
    assert cc["ok"] is True


def test_crosscheck_same_provider_marked_not_independent(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=StubFeed(_bars(days), provider="rds"))

    cc = report["crosscheck"]
    assert cc["enabled"] is True
    assert cc["independent"] is False


# ── 抽查失败数阈值（容忍整日上游抖动） ────────────────────────────────────

def test_crosscheck_tolerates_missing_days_within_threshold(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    first = days[0]  # size=2 抽样含首尾，备用源整日缺失首日
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=DropDaysFeed(_bars(days), provider="rds_promax",
                                     drop_days={first}),
        crosscheck_size=2,
        crosscheck_max_missing=2)

    cc = report["crosscheck"]
    assert cc["missing_days"] == 1
    assert cc["mismatch_count"] == 0
    assert cc["ok"] is True
    assert cc["max_missing_days"] == 2


def test_crosscheck_fails_when_missing_days_exceed_threshold(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    first = days[0]
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=DropDaysFeed(_bars(days), provider="rds_promax",
                                     drop_days={first}),
        crosscheck_size=2,
        crosscheck_max_missing=0)

    cc = report["crosscheck"]
    assert cc["missing_days"] == 1
    assert cc["max_missing_days"] == 0
    assert cc["ok"] is False
    assert any(m.get("reason") == "day_missing" for m in cc["mismatches"])


def test_crosscheck_value_deviation_not_exempted_by_threshold(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    alt = _bars(days)
    alt[-1]["close"] += 10.0  # 数值偏差，即使整日缺失阈值再大也不豁免
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=DropDaysFeed(alt, provider="rds_promax"),
        crosscheck_size=2,
        crosscheck_max_missing=5)

    cc = report["crosscheck"]
    assert cc["missing_days"] == 0
    assert cc["mismatch_count"] > 0
    assert cc["ok"] is False


def test_crosscheck_reports_missing_alternate_bar():
    day = "2026-01-05"
    primary = _minute_bars([day], bars_per_day=2)
    alternate = _minute_bars([day], bars_per_day=1)

    cc = _crosscheck(
        "sh600519", "15m", primary, StubFeed(alternate),
        size=1, tolerance=0.01, max_missing=1
    )

    assert cc["checked_bars"] == 1
    assert cc["mismatch_count"] == 1
    assert cc["mismatches"][0]["reason"] == "alt_missing"
    assert cc["ok"] is False


def test_crosscheck_caps_reported_mismatches():
    days = [f"2026-01-{day:02d}" for day in range(5, 26)]
    primary = _bars(days)
    alternate = _bars(days)
    for bar in alternate:
        bar["close"] += 10.0

    cc = _crosscheck(
        "sh600519", "1d", primary, StubFeed(alternate),
        size=21, tolerance=0.01, max_missing=1
    )

    assert cc["mismatch_count"] == 21
    assert len(cc["mismatches"]) == 20
    assert cc["ok"] is False


# ── 固化到默认配置（DownloadConfig / DEFAULT_DOWNLOAD_CONFIG） ─────────────

def test_default_download_config_values():
    c = DEFAULT_DOWNLOAD_CONFIG
    assert c.period == "1d"
    assert c.adjust == "qfq"
    assert c.force is False
    assert c.drop_auction_bar is True
    assert c.crosscheck_size == 3
    assert c.crosscheck_tolerance == 0.01
    assert c.crosscheck_max_missing == 1


def test_drop_auction_bars_rejects_flat_0930_only():
    raw = [
        {"date": "2026-01-05", "datetime": "2026-01-05 09:30",
         "open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0},
        {"date": "2026-01-05", "datetime": "2026-01-05 09:30",
         "open": 100.0, "close": 101.0, "high": 101.0, "low": 99.0},
        {"date": "2026-01-05", "datetime": "2026-01-05 09:45",
         "open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0},
    ]
    # 仅剔除完全扁（OHLC 全等）的 09:30 bar；非扁的 09:30 与其他时间的扁 bar 保留
    assert _drop_auction_bars(raw, "15m") == [
        raw[1], raw[2],
    ]
    # 日线不受影响
    assert _drop_auction_bars(raw, "1d") == raw


def test_minute_drop_auction_bar_default(tmp_path):
    days = _trade_days(START, END)
    bars = _minute_bars_with_auction(days, per_day=3)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, period="15m", snapshot_root=root,
        feed=StubFeed(bars, provider="rds"),
        crosscheck_feed=DropDaysFeed(bars, provider="rds_promax"))
    assert report["delivered"]["records"] == len(days) * 2  # 每交易日丢弃 09:30 扁 bar
    loader = SnapshotLoader(root=root)
    loaded = loader.load_market_data(report["snapshot_id"], granularity="15m")
    assert all(" 09:30" not in b["datetime"] for b in loaded)


def test_minute_keep_auction_bar_when_disabled(tmp_path):
    days = _trade_days(START, END)
    bars = _minute_bars_with_auction(days, per_day=3)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, period="15m", snapshot_root=root,
        feed=StubFeed(bars, provider="rds"),
        crosscheck_feed=DropDaysFeed(bars, provider="rds_promax"),
        drop_auction_bar=False)
    loader = SnapshotLoader(root=root)
    loaded = loader.load_market_data(report["snapshot_id"], granularity="15m")
    assert report["delivered"]["records"] == len(days) * 3
    assert sum(1 for b in loaded if " 09:30" in b["datetime"]) == len(days)


def test_config_disable_crosscheck(tmp_path):
    days = _trade_days(START, END)
    root = tmp_path / "snaps"
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=root,
        feed=StubFeed(_bars(days), provider="rds"),
        config=DownloadConfig(crosscheck_size=0))

    cc = report["crosscheck"]
    assert cc["enabled"] is False
    assert cc["ok"] is True


def test_crosscheck_size_zero_does_not_build_real_feed(monkeypatch, tmp_path):
    """P1-b：size=0 关闭抽查时不得构建真实独立数据源（保持离线契约）。"""
    import quant.data.local_download as ld

    def _boom(provider):
        raise RuntimeError("不应构建真实数据源")

    monkeypatch.setattr(ld, "_build_crosscheck_feed", _boom)
    days = _trade_days(START, END)
    report = download_and_verify(
        "sh600519", START, END, snapshot_root=tmp_path / "snaps",
        feed=StubFeed(_bars(days), provider="rds"), crosscheck_size=0)
    assert report["crosscheck"]["enabled"] is False


def test_custom_config_and_precedence(tmp_path):
    days = _trade_days(START, END)
    first = days[0]
    alt = DropDaysFeed(_bars(days), provider="rds_promax", drop_days={first})
    primary = StubFeed(_bars(days), provider="rds")
    cfg = DownloadConfig(crosscheck_size=2, crosscheck_max_missing=0)

    # 仅经 config 设定严格阈值：首个抽样日整日缺失 → 超限判失败
    strict = download_and_verify(
        "sh600519", START, END, snapshot_root=tmp_path / "a",
        feed=primary, crosscheck_feed=alt, config=cfg)
    assert strict["crosscheck"]["ok"] is False
    assert strict["crosscheck"]["missing_days"] == 1

    # 单项参数优先于 config：config 严格(0)，显式传 2 → 容忍通过
    per_call = download_and_verify(
        "sh600519", START, END, snapshot_root=tmp_path / "b",
        feed=StubFeed(_bars(days), provider="rds"),
        crosscheck_feed=DropDaysFeed(_bars(days), provider="rds_promax",
                                     drop_days={first}),
        config=cfg, crosscheck_max_missing=2)
    assert per_call["crosscheck"]["ok"] is True
