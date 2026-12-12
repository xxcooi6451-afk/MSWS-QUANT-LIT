import pytest

from quant.pool.store import PoolStore, normalize_codes


@pytest.fixture
def store(tmp_path):
    return PoolStore(str(tmp_path / "pools.json"))


def test_create_and_get(store):
    p = store.create("backtest", "根池", members=["600519", "000001"])
    assert p["id"].startswith("p_")
    assert p["members"] == ["sh600519", "sz000001"]
    got = store.get(p["id"])
    assert got["name"] == "根池"
    assert got["kind"] == "backtest"


def test_normalize_codes_dedup():
    assert normalize_codes(["600519", "sh600519", " 000001 "]) == ["sh600519", "sz000001"]


def test_kind_validation(store):
    with pytest.raises(ValueError):
        store.create("wtf", "x")


def test_parent_child_kind_must_match(store):
    root = store.create("backtest", "B")
    with pytest.raises(ValueError):
        store.create("predict", "P", parent_id=root["id"])
    child = store.create("backtest", "子", parent_id=root["id"])
    assert child["parent_id"] == root["id"]


def test_tree_structure(store):
    a = store.create("backtest", "A")
    b = store.create("backtest", "B", parent_id=a["id"])
    c = store.create("backtest", "C", parent_id=b["id"])
    tree = store.tree("backtest")
    assert len(tree) == 1
    assert tree[0]["children"][0]["id"] == b["id"]
    assert tree[0]["children"][0]["children"][0]["id"] == c["id"]


def test_update_rejects_cycle(store):
    a = store.create("backtest", "A")
    b = store.create("backtest", "B", parent_id=a["id"])
    with pytest.raises(ValueError):
        store.update(a["id"], {"parent_id": b["id"]})


def test_delete_cascade(store):
    a = store.create("backtest", "A")
    b = store.create("backtest", "B", parent_id=a["id"])
    p = store.create("predict", "P", linked_pool_id=a["id"])
    deleted = store.delete(a["id"])
    assert set(deleted) == {a["id"], b["id"]}
    assert store.get(p["id"])["linked_pool_id"] is None


def test_delete_no_cascade_blocked(store):
    a = store.create("backtest", "A")
    store.create("backtest", "B", parent_id=a["id"])
    with pytest.raises(ValueError):
        store.delete(a["id"], cascade=False)


def test_set_runtime_roundtrip(store):
    p = store.create("backtest", "A")
    store.set_runtime(p["id"], resolved={"members": ["sh600519"], "ts": 1})
    assert store.get(p["id"])["resolved"]["members"] == ["sh600519"]


def test_apply_patches_batch(store):
    a = store.create("theme", "A", pool_id="theme_batch_a")
    b = store.create("theme", "B", pool_id="theme_batch_b")
    updated = store.apply_patches(
        [
            {"id": a["id"], "members": ["600519"], "resolved": {"n": 1}},
            {"id": b["id"], "resolved": {"n": 2}},
            {"id": "missing", "resolved": {"n": 0}},
        ]
    )
    assert set(updated) == {a["id"], b["id"]}
    assert store.get(a["id"])["members"] == ["sh600519"]
    assert store.get(a["id"])["resolved"]["n"] == 1
    assert store.get(b["id"])["resolved"]["n"] == 2


def test_chain_order(store):
    a = store.create("backtest", "A")
    b = store.create("backtest", "B", parent_id=a["id"])
    c = store.create("backtest", "C", parent_id=b["id"])
    names = [n["name"] for n in store.chain(c["id"])]
    assert names == ["A", "B", "C"]
