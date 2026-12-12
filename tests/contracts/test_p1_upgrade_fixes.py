"""P1 升级修复契约：错误隔离、完整数据身份、快照回放。"""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

_MOCK_BARS = [
    {
        "date": f"2018-01-{(index % 28) + 1:02d}",
        "open": 100.0 + index,
        "close": 101.0 + index,
        "high": 102.0 + index,
        "low": 99.0 + index,
        "volume": 1000000 + index * 10000,
    }
    for index in range(60)
]


def _base_config():
    return {
        "code": "sh600519",
        "start": "2018-01-01",
        "end": "2018-03-01",
        "type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.03,
        "slippage": 0.1,
    }


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    import quant.backtest.strategy as strategy
    import quant.data.provider as provider
    import quant.services.backtest_service as bs

    class MockCore:
        @staticmethod
        def norm_code(code):
            return (code or "").strip().lower()

        @staticmethod
        def tencent_klines(code, start, end):
            return _MOCK_BARS if code == "sh600519" else []

        @staticmethod
        def signals_ma(closes, short, long_window):
            return [0] * len(closes)

    monkeypatch.setitem(sys.modules, "core", MockCore)
    monkeypatch.setattr(bs, "_core", MockCore)
    monkeypatch.setattr(strategy, "_core", MockCore)
    monkeypatch.setattr(provider._core, "tencent_klines", MockCore.tencent_klines)
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "gate.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None
    return bs.BacktestService()


class TestQ1ReportFailureIsolation:
    def test_dashboard_failure_does_not_fail_walk_forward(self, tmp_path, monkeypatch):
        """看板生成失败只降级记录，主回测结果必须返回。"""
        import quant.services.backtest_service as bs
        from quant.backtest import walk_forward, wf_report, wf_visualizer

        class FakeResult:
            @staticmethod
            def to_dict():
                return {"status": "ok"}

        monkeypatch.setattr(
            walk_forward, "walk_forward",
            lambda config, **kwargs: FakeResult())
        monkeypatch.setattr(
            wf_visualizer, "render_wf_dashboard",
            lambda result, output_dir: (_ for _ in ()).throw(RuntimeError("boom")))
        monkeypatch.setattr(
            wf_report, "render_wf_html", lambda result, path: None)

        record = bs.run_walk_forward(
            {},
            persist_dir=tmp_path / "persist",
            dashboard_dir=tmp_path / "dashboard",
            report_path=tmp_path / "report.html",
        )
        assert record["result"] == {"status": "ok"}


class TestR1BarsHashCoversOhlcv:
    @pytest.mark.parametrize(
        ("field", "changed_value"),
        [
            ("open", 103.0),
            ("high", 104.0),
            ("low", 97.0),
            ("volume", 2000000.0),
        ],
    )
    def test_hash_changes_when_non_close_field_changes(self, field, changed_value):
        """dataset_sha256 必须覆盖完整 OHLCV，而不是 date+close。"""
        from quant.services.backtest_service import _bars_sha256

        base = dict(_MOCK_BARS[0])
        changed = dict(base, **{field: changed_value})
        assert _bars_sha256([base]) != _bars_sha256([changed])


class TestR2ExplicitSnapshotReplay:
    @staticmethod
    def _create_snapshot(snapshot_root, source_dir):
        from quant.data.snapshot import SnapshotManager

        rows = []
        start_day = date(2018, 11, 1)
        for index in range(121):
            day = start_day + timedelta(days=index)
            rows.append(
                f"{day.isoformat()},{90.0 + index},{91.0 + index},"
                f"{92.0 + index},{89.0 + index},{1000000 + index}"
            )
        (source_dir / "market").mkdir(parents=True, exist_ok=True)
        (source_dir / "market" / "daily.csv").write_text(
            "date,open,close,high,low,volume\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        return SnapshotManager(root=snapshot_root).create(
            snapshot_id="SNAP-REPLAY-001",
            source_dir=source_dir,
            dataset_name="contract",
            dataset_version="v1",
        )

    def test_explicit_snapshot_is_replayed_within_requested_range(
            self, svc, tmp_path, monkeypatch):
        """显式 snapshot_id 必须作为数据源回放，而不是仅校验元数据。"""
        import quant.data.snapshot as snapshot_module
        import quant.services.backtest_service as bs

        self._create_snapshot(tmp_path / "snaps", tmp_path / "source")
        monkeypatch.setattr(
            snapshot_module, "DEFAULT_SNAPSHOT_ROOT", tmp_path / "snaps")

        fetch_calls = []

        def fetch(code, start, end):
            fetch_calls.append(code)
            return _MOCK_BARS if code == "sh600519" else []

        monkeypatch.setattr(
            bs, "_resolve_data_source", lambda config: (fetch, "mock"))

        config = {
            **_base_config(),
            "start": "2019-01-01",
            "end": "2019-03-01",
            "snapshot_id": "SNAP-REPLAY-001",
            "submit_to_store": False,
        }
        record = svc.run(config)

        assert record["data_source"] == "snapshot:SNAP-REPLAY-001"
        assert record["nav"][0]["date"] == "2019-01-01"
        assert record["nav"][-1]["date"] == "2019-03-01"
        assert "sh600519" not in fetch_calls
