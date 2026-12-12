"""B 系列 ③：因子值存储层（factor_store）契约测试。

纯本地文件 I/O，零网络。所有用例用 tmp_path 覆盖 root，隔离仓库 data/factor。

覆盖：
  1. store→load 往返一致（值与 index/columns 无损）
  2. manifest checksum 生成、load 校验通过
  3. 篡改 csv 后 load 抛 FactorStoreError
  4. load 缺失因子抛 FactorStoreError
  5. has_factor 正确判别
  6. backfill_incremental 不产生重复日期、返回新增行数、列不一致抛错
  7. list_factors 记录数目与字段
"""
import hashlib
import json

import pandas as pd
import pytest

from quant.data.factor_store import (
    backfill_incremental,
    has_factor,
    list_factors,
    load_factor,
    store_factor,
)
from quant.exceptions import FactorStoreError


def _frame(dates, symbols):
    idx = pd.to_datetime(dates)
    cols = {
        s: [float(j * 10.0 + i) for i in range(len(idx))]
        for j, s in enumerate(symbols)
    }
    return pd.DataFrame(cols, index=idx)


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. 往返一致 ─────────────────────────────────────────────────────────────
def test_store_load_roundtrip(tmp_path):
    zoo, fid = "alpha101", "alpha001"
    frame = _frame(["2021-01-04", "2021-01-05"], ["600000", "000001"])
    store_factor(zoo, fid, frame, root=tmp_path)

    out = load_factor(zoo, fid, root=tmp_path)
    assert list(out.index) == list(frame.index)
    assert list(out.columns) == list(frame.columns)
    pd.testing.assert_frame_equal(out, frame)


# ── 2. manifest checksum ────────────────────────────────────────────────────
def test_manifest_checksum_generated_and_verified(tmp_path):
    zoo, fid = "qtl", "kup"
    frame = _frame(["2021-01-04"], ["600000"])
    store_factor(zoo, fid, frame, meta={"class_": "bot", "prep": "id"},
                       root=tmp_path)

    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = f"{zoo}/{fid}"
    record = manifest["factors"][key]
    assert record["checksum"] == _sha256(tmp_path / zoo / f"{fid}.csv")
    assert record["rows"] == 1
    assert record["cols"] == 1
    assert record["class_"] == "bot"
    assert record["prep"] == "id"

    # load 校验通过
    load_factor(zoo, fid, root=tmp_path)


# ── 3. 篡改 csv 后 load 抛错 ───────────────────────────────────────────────
def test_tampered_csv_load_raises(tmp_path):
    zoo, fid = "base", "mom_20"
    store_factor(zoo, fid, _frame(["2021-01-04"], ["600000"]), root=tmp_path)
    (tmp_path / zoo / f"{fid}.csv").write_text("tampered", encoding="utf-8")

    with pytest.raises(FactorStoreError, match="(?i)checksum"):
        load_factor(zoo, fid, root=tmp_path)


# ── 4. load 缺失因子抛错 ───────────────────────────────────────────────────
def test_load_missing_raises(tmp_path):
    with pytest.raises(FactorStoreError):
        load_factor("zoo", "nope", root=tmp_path)


# ── 4b. manifest 缺/空 checksum 记录必须抛错，杜绝篡改静默放行 ──────────
def test_load_raises_when_manifest_missing_checksum(tmp_path):
    zoo, fid = "zoo", "nocs"
    store_factor(zoo, fid, _frame(["2021-01-04"], ["600000"]), root=tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = f"{zoo}/{fid}"
    # 删除该因子的 checksum 记录（记录缺失场景）
    del manifest["factors"][key]["checksum"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(FactorStoreError, match="缺少 checksum 记录"):
        load_factor(zoo, fid, root=tmp_path)


def test_load_raises_when_manifest_checksum_empty(tmp_path):
    zoo, fid = "zoo", "emptycs"
    store_factor(zoo, fid, _frame(["2021-01-04"], ["600000"]), root=tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = f"{zoo}/{fid}"
    # 将 checksum 置空（记录存在但无有效校验值）
    manifest["factors"][key]["checksum"] = ""
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(FactorStoreError, match="缺少 checksum 记录"):
        load_factor(zoo, fid, root=tmp_path)


# ── 5. has_factor ──────────────────────────────────────────────────────────
def test_has_factor(tmp_path):
    zoo, fid = "acad", "smb"
    assert has_factor(zoo, fid, root=tmp_path) is False
    store_factor(zoo, fid, _frame(["2021-01-04"], ["600000"]), root=tmp_path)
    assert has_factor(zoo, fid, root=tmp_path) is True
    assert has_factor(zoo, "missing", root=tmp_path) is False


# ── 6. backfill 增量 ───────────────────────────────────────────────────────
def test_backfill_dedup_and_count(tmp_path):
    zoo, fid = "acad", "hml"
    stored = _frame(["2021-01-04", "2021-01-05"], ["600000"])
    store_factor(zoo, fid, stored, root=tmp_path)

    new = _frame(["2021-01-05", "2021-01-06", "2021-01-07"], ["600000"])
    # 2021-01-05 重复 → 不算新增
    added = backfill_incremental(zoo, fid, new, root=tmp_path)
    assert added == 2

    out = load_factor(zoo, fid, root=tmp_path)
    assert out.index.is_unique
    assert len(out) == 4
    # 已存行优先（2021-01-05 仍取旧值）
    assert out.loc["2021-01-05", "600000"] == stored.loc["2021-01-05", "600000"]


def test_backfill_fresh_store_returns_all_rows(tmp_path):
    zoo, fid = "acad", "rmw"
    new = _frame(["2021-01-08", "2021-01-09", "2021-01-08"], ["600000"])
    added = backfill_incremental(zoo, fid, new, root=tmp_path)
    assert added == 2  # 内部重复日期去重
    out = load_factor(zoo, fid, root=tmp_path)
    assert out.index.is_unique
    assert len(out) == 2


def test_backfill_column_mismatch_raises(tmp_path):
    zoo, fid = "acad", "cma"
    store_factor(zoo, fid, _frame(["2021-01-04"], ["600000"]), root=tmp_path)
    bad = _frame(["2021-01-04"], ["600000", "000001"])
    with pytest.raises(FactorStoreError, match="(?i)column"):
        backfill_incremental(zoo, fid, bad, root=tmp_path)


# ── 7. list_factors ────────────────────────────────────────────────────────
def test_list_factors_counts_and_fields(tmp_path):
    store_factor("z1", "f1", _frame(["2021-01-04"], ["600000"]),
                 meta={"class_": "mom"}, root=tmp_path)
    store_factor("z2", "f2", _frame(["2021-01-04"], ["600000"]),
                 meta={"prep": "std"}, root=tmp_path)

    records = list_factors(root=tmp_path)
    assert len(records) == 2
    by_key = {f"{r.zoo}/{r.id}": r for r in records}
    assert set(by_key) == {"z1/f1", "z2/f2"}
    r = by_key["z1/f1"]
    assert r.zoo == "z1" and r.id == "f1"
    assert r.checksum
    assert r.created_at
    assert r.rows == 1 and r.cols == 1
    assert r.class_ == "mom"


# ── 8. 回退默认 root（不传 root 时落到 DEFAULT_FACTOR_ROOT）────────────────
def test_default_root_fallback(tmp_path, monkeypatch):
    import quant.data.factor_store as fs

    monkeypatch.setattr(fs, "DEFAULT_FACTOR_ROOT", tmp_path / "factor")
    monkeypatch.delenv("QUANT_FACTOR_ROOT", raising=False)

    zoo, fid = "dflt", "mom"
    frame = _frame(["2021-01-04", "2021-01-05"], ["600000"])
    store_factor(zoo, fid, frame)

    assert has_factor(zoo, fid)
    out = load_factor(zoo, fid)
    pd.testing.assert_frame_equal(out, frame)

    records = list_factors()
    assert any(r.zoo == zoo and r.id == fid for r in records)
