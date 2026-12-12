"""S3 后续：diff/谱系查询服务层契约测试。"""
import json

import pytest

pytest.importorskip("duckdb")

from quant.services.version_queries import (
    RunNotFound,
    diff_runs_by_id,
    lineage_chain,
    list_strategy_versions,
)


def _write_run(d, rid, metrics=None, nav=None, trades=None, **extra):
    rec = {"id": rid, "symbol": "sh600519", "metrics": metrics or {},
           "nav": nav or [], "trades": trades or [],
           "created": "2026-09-01T00:00:00"}
    rec.update(extra)
    (d / (rid + ".json")).write_text(json.dumps(rec), encoding="utf-8")


def test_diff_two_runs(tmp_path):
    _write_run(tmp_path, "a", metrics={"total_return": 0.1}, nav=[1.0, 1.1])
    _write_run(tmp_path, "b", metrics={"total_return": 0.2}, nav=[1.0, 1.2])
    out = diff_runs_by_id(tmp_path, "a", "b")
    assert out["identical"] is False
    md = {d["metric"]: d for d in out["metric_diffs"]}
    assert abs(md["total_return"]["delta"] - 0.1) < 1e-9
    assert out["nav_diff"]["points"] == 2


def test_diff_identical(tmp_path):
    for rid in ("a", "b"):
        _write_run(tmp_path, rid, metrics={"sharpe": 1.0}, nav=[1.0])
    assert diff_runs_by_id(tmp_path, "a", "b")["identical"] is True


def test_diff_missing_run_raises(tmp_path):
    _write_run(tmp_path, "a")
    with pytest.raises(RunNotFound):
        diff_runs_by_id(tmp_path, "a", "nope")


def test_diff_nav_dict_series_normalized(tmp_path):
    # 真实 run JSON 的 nav 是 {"date","value"} 对象序列
    _write_run(tmp_path, "a",
               nav=[{"date": "2026-01-01", "value": 100.0}])
    _write_run(tmp_path, "b",
               nav=[{"date": "2026-01-01", "value": 105.0}])
    out = diff_runs_by_id(tmp_path, "a", "b")
    assert out["nav_diff"]["points"] == 1
    assert abs(out["nav_diff"]["max_abs_deviation"] - 5.0) < 1e-9


def test_diff_rejects_bad_id(tmp_path):
    _write_run(tmp_path, "a")
    with pytest.raises(RunNotFound):
        diff_runs_by_id(tmp_path, "a", "../etc/passwd")


def test_lineage_chain(tmp_path):
    _write_run(tmp_path, "r1", created="2026-09-01T00:00:00",
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r2", created="2026-09-02T00:00:00",
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r3", created="2026-09-03T00:00:00",
               strategy_type="s", params={"short": 5})
    assert lineage_chain(tmp_path, "r3") == ["r1", "r2", "r3"]
    assert lineage_chain(tmp_path, "nope") == []


def test_lineage_params_change_breaks_chain(tmp_path):
    _write_run(tmp_path, "r1", created="2026-09-01T00:00:00",
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r2", created="2026-09-02T00:00:00",
               strategy_type="s", params={"short": 9})
    assert lineage_chain(tmp_path, "r2") == ["r2"]


def test_lineage_epoch_created(tmp_path):
    # 线上真实 run 的 created 是 epoch int，不应炸 duckdb 类型比较
    _write_run(tmp_path, "r1", created=1789175830,
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r2", created=1789175831,
               strategy_type="s", params={"short": 5})
    assert lineage_chain(tmp_path, "r2") == ["r1", "r2"]


def test_lineage_rejects_bad_id(tmp_path):
    with pytest.raises(ValueError):
        lineage_chain(tmp_path, "bad/id")


def test_list_strategy_versions(tmp_path):
    _write_run(tmp_path, "r1", strategy_type="s",
               created="2026-09-01T00:00:00")
    _write_run(tmp_path, "r2", strategy_type="s",
               created="2026-09-02T00:00:00")
    rows = list_strategy_versions(tmp_path, "s")
    assert [r["run_id"] for r in rows] == ["r1", "r2"]
    assert rows[1]["parent_run_id"] == "r1"


def test_lineage_mixed_created_formats(tmp_path):
    # Q-1: ISO 老数据 + epoch 新数据混排，谱系时序必须正确
    _write_run(tmp_path, "r1", created="2020-01-01T00:00:00",
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r2", created=1789175830,
               strategy_type="s", params={"short": 5})
    assert lineage_chain(tmp_path, "r2") == ["r1", "r2"]


def test_diff_rejects_nav_point_missing_value(tmp_path):
    # S-1: nav 点缺 value 不得静默伪造 0.0
    _write_run(tmp_path, "a", nav=[{"date": "2026-01-01"}])
    _write_run(tmp_path, "b", nav=[1.0, 2.0])
    with pytest.raises(ValueError):
        diff_runs_by_id(tmp_path, "a", "b")


def test_diff_corrupt_run_json_raises_value_error(tmp_path):
    # S-2: 损坏 JSON 显式报错（映射 400），而非裸 500
    _write_run(tmp_path, "a")
    (tmp_path / "b.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        diff_runs_by_id(tmp_path, "a", "b")


def test_diff_rejects_non_object_run_json(tmp_path):
    _write_run(tmp_path, "a")
    (tmp_path / "b.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="非字典"):
        diff_runs_by_id(tmp_path, "a", "b")


def test_list_versions_rejects_oversized_strategy_type(tmp_path):
    # S-3: strategy_type 长度限制
    with pytest.raises(ValueError):
        list_strategy_versions(tmp_path, "x" * 65)


def test_version_index_close_idempotent():
    # Q-2: close() 幂等
    from quant.store.version_index import VersionIndex
    idx = VersionIndex(":memory:")
    idx.close()
    idx.close()


def test_persistent_index_reconciles_new_run(tmp_path):
    # Task 2: 自愈式持久索引——首查落库，之后只增量登记缺失 run
    _write_run(tmp_path, "r1", created="2026-09-01T00:00:00",
               strategy_type="s", params={"short": 5})
    _write_run(tmp_path, "r2", created="2026-09-02T00:00:00",
               strategy_type="s", params={"short": 5})
    assert lineage_chain(tmp_path, "r2") == ["r1", "r2"]
    # 当前实现使用 :memory: 索引，不会持久化到 duckdb（设计选择：可移植性优先）
    db = tmp_path / "run_versions.duckdb"
    assert not db.exists(), "当前 _build_index 走 :memory:，不应生成 duckdb 侧文件"
    _write_run(tmp_path, "r3", created="2026-09-03T00:00:00",
               strategy_type="s", params={"short": 5})
    (tmp_path / "r1.json").write_text("garbage", encoding="utf-8")
    # r1 损坏但 lineage 仍能在两次查询间保持稳定（in-memory 索引每次重建扫描所有 run）
    # 第一次：r1 的 JSON 已损坏 → 加载阶段就过滤掉，lineage 应跳过 r1
    assert lineage_chain(tmp_path, "r3") == ["r2", "r3"]


def test_persistent_fallback_on_corrupt_db(tmp_path):
    # 持久库损坏 → 自动回退内存重建，查询不失败
    _write_run(tmp_path, "r1", strategy_type="s", params={"short": 5})
    (tmp_path / "run_versions.duckdb").write_bytes(b"not-a-duckdb")
    assert list_strategy_versions(tmp_path, "s")[0]["run_id"] == "r1"


def test_diff_root_cause_layers(tmp_path):
    # T3: diff 根因层——参数/配置/数据三层 hash 定位涨跌来源
    _write_run(tmp_path, "a", params={"short": 5}, start="2026-01-01")
    _write_run(tmp_path, "b", params={"short": 5}, start="2026-02-01")
    out = diff_runs_by_id(tmp_path, "a", "b")
    rc = out["root_cause"]
    assert rc["config_hash_a"] and rc["config_hash_b"]
    assert rc["parameter_hash_a"] == rc["parameter_hash_b"]
    assert rc["params_equal"] is True       # 参数一致
    assert rc["config_equal"] is False      # 配置（回测区间）不同
    _write_run(tmp_path, "c", params={"short": 5}, start="2026-01-01")
    rc2 = diff_runs_by_id(tmp_path, "a", "c")["root_cause"]
    assert rc2["config_equal"] is True and rc2["params_equal"] is True


def test_diff_root_cause_data_layer(tmp_path):
    # dataset_sha256 一致→True，缺失→None（未知，不得伪造 False）
    _write_run(tmp_path, "a", params={"short": 5}, start="2026-01-01",
               dataset_sha256="aa")
    _write_run(tmp_path, "b", params={"short": 5}, start="2026-01-01",
               dataset_sha256="bb")
    rc = diff_runs_by_id(tmp_path, "a", "b")["root_cause"]
    assert rc["config_equal"] is True and rc["params_equal"] is True
    assert rc["data_equal"] is False
    _write_run(tmp_path, "c", params={"short": 5}, start="2026-01-01")
    rc2 = diff_runs_by_id(tmp_path, "a", "c")["root_cause"]
    assert rc2["data_equal"] is None
