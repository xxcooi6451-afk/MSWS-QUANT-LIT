"""TdxLocalProvider unit tests (mocked tdxdata + optional live vipdoc)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from quant.data.providers.registry import create_feed_provider
from quant.data.providers.tdx_local import (
    TdxLocalProvider,
    coverage_range,
    day_bar_to_dict,
    read_day_bars,
    resolve_vipdoc_root,
)


@dataclass
class _FakeDayBar:
    date: int
    open: float
    high: float
    low: float
    close: float
    amount: float
    vol: float


class _FakeStore:
    def __init__(self, vipdoc: str):
        self.vipdoc = vipdoc

    def read(self, _code: str, kind: str = "day"):
        assert kind == "day"
        return [
            _FakeDayBar(20230103, 10.0, 11.0, 9.5, 10.5, 1e6, 1000),
            _FakeDayBar(20230104, 10.5, 11.2, 10.0, 11.0, 1.1e6, 1100),
            _FakeDayBar(20230105, 11.0, 11.5, 10.8, 11.2, 1.2e6, 1200),
        ]


def test_day_bar_to_dict_formats_iso_date():
    row = day_bar_to_dict(_FakeDayBar(20230103, 1, 2, 0.5, 1.5, 9, 8))
    assert row["date"] == "2023-01-03"
    assert row["open"] == 1.0
    assert row["volume"] == 8.0


def test_resolve_vipdoc_prefers_env(monkeypatch, tmp_path):
    vip = tmp_path / "vipdoc"
    vip.mkdir()
    monkeypatch.setenv("TDX_VIPDOC", str(vip))
    assert resolve_vipdoc_root() == vip


def test_fetch_filters_date_range(monkeypatch, tmp_path):
    vip = tmp_path / "vipdoc"
    vip.mkdir()

    class FakeTdx:
        VipdocStore = _FakeStore

    monkeypatch.setitem(__import__("sys").modules, "tdxdata", FakeTdx)
    provider = TdxLocalProvider(vipdoc=vip)
    assert provider.is_available() is True
    assert provider.adjust == "none"

    result = provider.fetch("sh600519", "2023-01-04", "2023-01-05", period="1d")
    assert [b["date"] for b in result.bars] == ["2023-01-04", "2023-01-05"]
    assert result.request.source == "tdx_local"
    assert result.request.records == 2


def test_fetch_rejects_intraday(monkeypatch, tmp_path):
    vip = tmp_path / "vipdoc"
    vip.mkdir()

    class FakeTdx:
        VipdocStore = _FakeStore

    monkeypatch.setitem(__import__("sys").modules, "tdxdata", FakeTdx)
    provider = TdxLocalProvider(vipdoc=vip)
    with pytest.raises(ValueError, match="1d"):
        provider.fetch("600519", "2023-01-01", "2023-01-31", period="1m")


def test_create_feed_provider_aliases():
    p1 = create_feed_provider("tdx")
    p2 = create_feed_provider("tdx_local")
    assert p1 is not None and p1.provider_id == "tdx"
    assert p2 is not None and p2.provider_id == "tdx"


def test_unavailable_without_vipdoc(monkeypatch, tmp_path):
    missing = tmp_path / "nope"
    monkeypatch.delenv("TDX_VIPDOC", raising=False)
    monkeypatch.delenv("TDX_PATH", raising=False)
    provider = TdxLocalProvider(vipdoc=missing)
    # tdxdata may be installed; availability still False if dir missing
    assert provider.is_available() is False


def test_available_with_struct_fallback(monkeypatch, tmp_path):
    monkeypatch.setitem(__import__("sys").modules, "tdxdata", None)
    provider = TdxLocalProvider(vipdoc=tmp_path)
    assert provider.is_available() is True


def test_coverage_range_mocked(monkeypatch, tmp_path):
    vip = tmp_path / "vipdoc"
    vip.mkdir()

    class FakeTdx:
        VipdocStore = _FakeStore

    monkeypatch.setitem(__import__("sys").modules, "tdxdata", FakeTdx)
    cov = coverage_range("sh600519", vipdoc=vip)
    assert cov["ok"] is True
    assert cov["start"] == "2023-01-03"
    assert cov["end"] == "2023-01-05"
    assert cov["bars"] == 3


@pytest.mark.skipif(
    not Path(r"D:\tdx\vipdoc").is_dir(),
    reason="local vipdoc not present",
)
def test_live_vipdoc_read_smoke():
    bars = read_day_bars("sh600519", "2024-01-01", "2024-03-31")
    assert len(bars) > 20
    assert {"date", "open", "high", "low", "close", "volume"} <= set(bars[0])
    assert bars[0]["date"] <= bars[-1]["date"]
    cov = coverage_range("sz000001")
    assert cov["ok"] is True
    assert cov["start"] <= cov["end"]
    assert cov["bars"] > 0
