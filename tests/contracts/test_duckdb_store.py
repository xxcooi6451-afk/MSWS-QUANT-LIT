"""M6: DuckRunStore 契约测试。"""
import json

import pytest

duckdb = pytest.importorskip("duckdb")

from quant.store.duckdb_store import DuckRunStore


def _sample_record(**over):
    rec = {
        "id": "20260919_abc123",
        "symbol": "sh600519",
        "start": "2026-01-01",
        "end": "2026-03-01",
        "strategy": "双均线",
        "strategy_type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.0003,
        "slippage": 0.001,
        "engine_version": "v2",
        "data_source": "mock",
        "metrics": {"total_return": 0.12, "sharpe": 1.5,
                    "max_drawdown": -0.05, "win_rate": 0.55},
        "nav": [1.0, 1.05, 1.12],
        "bench": [1.0, 1.01, 1.02],
        "trades": [{"date": "2026-01-05", "side": "buy", "qty": 100}],
        "created": "2026-09-19T10:00:00",
    }
    rec.update(over)
    return rec


def test_insert_and_get_roundtrip(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    rec = _sample_record()
    store.insert_run(rec)
    got = store.get_run(rec["id"])
    assert got is not None
    assert got["id"] == rec["id"]
    assert got["strategy_type"] == "ma_cross"
    assert got["metrics"]["sharpe"] == 1.5
    assert got["nav"] == [1.0, 1.05, 1.12]
    assert got["trades"][0]["side"] == "buy"


def test_get_missing_returns_none(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    assert store.get_run("nope") is None


def test_insert_upsert_replaces(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    store.insert_run(_sample_record())
    store.insert_run(_sample_record(metrics={"sharpe": 2.0}))
    assert store.get_run(_sample_record()["id"])["metrics"]["sharpe"] == 2.0


def test_list_runs_filter_and_sort(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    store.insert_run(_sample_record(id="r1", strategy_type="ma_cross",
                                    metrics={"sharpe": 1.0}))
    store.insert_run(_sample_record(id="r2", strategy_type="kdj",
                                    metrics={"sharpe": 2.5}))
    store.insert_run(_sample_record(id="r3", strategy_type="kdj",
                                    symbol="sz000001",
                                    metrics={"sharpe": 0.5}))
    all_rows = store.list_runs()
    assert len(all_rows) == 3
    kdj = store.list_runs(strategy_type="kdj")
    assert [r["id"] for r in kdj] == ["r2", "r3"]
    only = store.list_runs(strategy_type="kdj", symbol="sz000001")
    assert [r["id"] for r in only] == ["r3"]
    assert "nav" not in kdj[0] and "trades" not in kdj[0]
    assert kdj[0]["metrics"]["sharpe"] == 2.5


def test_list_runs_date_range_and_limit(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    for i, d in enumerate(["2026-01-01", "2026-02-01", "2026-03-01"]):
        store.insert_run(_sample_record(id=f"r{i}", start=d,
                                        created=f"2026-09-0{i+1}T00:00:00"))
    rows = store.list_runs(start_after="2026-01-15", order_by="created",
                           desc=False)
    assert [r["id"] for r in rows] == ["r1", "r2"]
    assert len(store.list_runs(limit=2)) == 2


def test_list_runs_rejects_bad_order_by(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    with pytest.raises(ValueError):
        store.list_runs(order_by="1;DROP TABLE runs--")


def test_ingest_legacy_dir(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "a.json").write_text(
        json.dumps(_sample_record(id="la")), encoding="utf-8")
    (runs_dir / "b.json").write_text(
        json.dumps(_sample_record(id="lb", strategy_type="kdj")),
        encoding="utf-8")
    (runs_dir / "a.json.attribution.json").write_text("{}", encoding="utf-8")
    (runs_dir / "broken.json").write_text("{not json", encoding="utf-8")
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    n, skipped = store.ingest_legacy_dir(str(runs_dir))
    assert n == 2 and skipped == 1
    assert store.get_run("la")["strategy_type"] == "ma_cross"
    store.ingest_legacy_dir(str(runs_dir))
    assert len(store.list_runs()) == 2


def test_store_persists_across_connections(tmp_path):
    p = str(tmp_path / "runs.duckdb")
    s1 = DuckRunStore(p)
    s1.insert_run(_sample_record(id="keep"))
    s1.close()
    assert DuckRunStore(p).get_run("keep") is not None


def test_insert_missing_id_raises(tmp_path):
    store = DuckRunStore(str(tmp_path / "runs.duckdb"))
    with pytest.raises(KeyError):
        store.insert_run({"symbol": "x"})


def test_cli_duckdb_import(tmp_path, capsys):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "x.json").write_text(
        json.dumps(_sample_record(id="cx")), encoding="utf-8")
    from quant.store.duckdb_cli import main as cli_main
    rc = cli_main([str(runs_dir), "--db", str(tmp_path / "r.duckdb")])
    assert rc == 0
    assert "imported=1" in capsys.readouterr().out
    assert DuckRunStore(str(tmp_path / "r.duckdb")).get_run("cx") is not None
