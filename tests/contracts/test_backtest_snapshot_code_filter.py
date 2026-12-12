"""Regression: live data_source must not bind board-section snapshots as stock bars."""
from __future__ import annotations

from quant.services.backtest_service_execution import BacktestExecutionMixin


class _Host(BacktestExecutionMixin):
    pass


def test_bar_matches_code_digits_and_prefix():
    host = _Host()
    assert host._bar_matches_code({"code": "sz003040"}, "003040")
    assert host._bar_matches_code({"code": "003040"}, "sz003040")
    assert not host._bar_matches_code({"code": "BK0420"}, "003040")
    assert not host._bar_matches_code({"code": "sh600519"}, "003040")


def test_live_stockdb_skips_snapshot_auto_bind(tmp_path, monkeypatch):
    """stockdb/tdx/tencent must call fetch_fn directly even when SNAP-* exist."""
    import quant.data.snapshot as snap_mod

    snap_root = tmp_path / "snapshots"
    fake = snap_root / "SNAP-BOARD-FAKE"
    fake.mkdir(parents=True)
    monkeypatch.setattr(snap_mod, "DEFAULT_SNAPSHOT_ROOT", snap_root)

    called = {"n": 0}

    def fetch_fn(code, start, end):
        called["n"] += 1
        return [
            {
                "date": f"2024-01-{i + 1:02d}",
                "open": 10,
                "high": 11,
                "low": 9,
                "close": 10 + i * 0.01,
                "volume": 1e6,
            }
            for i in range(50)
        ]

    class _App:
        def log_event(self, **kwargs):
            return None

    bars, source = _Host()._load_bars(
        _App(),
        {},
        fetch_fn,
        "stockdb",
        "sz003040",
        "2024-01-01",
        "2024-03-01",
    )
    assert source == "stockdb"
    assert called["n"] == 1
    assert len(bars) == 50
