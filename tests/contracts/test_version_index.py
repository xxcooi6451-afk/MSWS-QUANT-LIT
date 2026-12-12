"""S3: 回测版本注册与谱系契约测试。"""
import pytest

pytest.importorskip("duckdb")

from quant.store.duckdb_store import DuckRunStore
from quant.store.version_index import VersionIndex


def _rec(rid, stype="ma_cross", created="2026-09-01T00:00:00", **over):
    rec = {"id": rid, "symbol": "sh600519", "start": "2026-01-01",
           "end": "2026-03-01", "strategy_type": stype,
           "params": {"short": 5}, "cash": 1e5, "fee": 3e-4,
           "slippage": 1e-3, "metrics": {"sharpe": 1.0},
           "created": created}
    rec.update(over)
    return rec


@pytest.fixture
def store(tmp_path):
    return DuckRunStore(str(tmp_path / "v.duckdb"))


def test_register_computes_hashes_and_first_parent(store):
    idx = VersionIndex(store)
    ver = idx.register(_rec("r1"))
    assert ver["run_id"] == "r1"
    assert len(ver["config_hash"]) == 64
    assert len(ver["parameter_hash"]) == 64
    assert ver["parent_run_id"] is None


def test_parent_chain_links_same_config(store):
    idx = VersionIndex(store)
    idx.register(_rec("r1", created="2026-09-01T00:00:00"))
    v2 = idx.register(_rec("r2", created="2026-09-02T00:00:00"))
    assert v2["parent_run_id"] == "r1"
    v3 = idx.register(_rec("r3", created="2026-09-03T00:00:00"))
    assert v3["parent_run_id"] == "r2"


def test_different_config_not_chained(store):
    idx = VersionIndex(store)
    idx.register(_rec("r1"))
    v2 = idx.register(_rec("r2", params={"short": 6}))
    assert v2["parent_run_id"] is None


def test_list_versions_sorted(store):
    idx = VersionIndex(store)
    idx.register(_rec("r2", created="2026-09-02T00:00:00"))
    idx.register(_rec("r1", stype="kdj", created="2026-09-01T00:00:00"))
    idx.register(_rec("r3", created="2026-09-03T00:00:00"))
    rows = idx.list_versions("ma_cross")
    assert [r["run_id"] for r in rows] == ["r2", "r3"]
    assert rows[1]["parent_run_id"] == "r2"


def test_lineage_chain(store):
    idx = VersionIndex(store)
    idx.register(_rec("r1", created="2026-09-01T00:00:00"))
    idx.register(_rec("r2", created="2026-09-02T00:00:00"))
    idx.register(_rec("r3", created="2026-09-03T00:00:00"))
    assert idx.lineage("r3") == ["r1", "r2", "r3"]
    assert idx.lineage("r1") == ["r1"]
    assert idx.lineage("missing") == []


def test_register_then_diff_two_versions(store):
    from quant.backtest.run_diff import diff_runs
    idx = VersionIndex(store)
    v1 = _rec("v1", metrics={"sharpe": 1.0})
    v2 = _rec("v2", metrics={"sharpe": 1.5},
              created="2026-09-02T00:00:00")
    idx.register(v1)
    ver2 = idx.register(v2)
    assert ver2["parent_run_id"] == "v1"
    rep = diff_runs(v1, v2)
    assert rep.identical is False
    assert {d["metric"] for d in rep.metric_diffs} == {"sharpe"}
    v3 = _rec("v3", params={"short": 9},
              created="2026-09-03T00:00:00")
    assert idx.register(v3)["parent_run_id"] is None
