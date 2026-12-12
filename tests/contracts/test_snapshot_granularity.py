"""P2 Task1：Snapshot 多粒度布局契约（market/{granularity}.csv）。"""
import json

import pytest

from quant.common.errors import SnapshotIntegrityError
from quant.data.snapshot import SnapshotLoader, SnapshotManager


def _make_src(tmp_path, with_daily=True, with_5m=True):
    src = tmp_path / "src"
    (src / "market").mkdir(parents=True)
    if with_daily:
        (src / "market" / "daily.csv").write_text(
            "date,open,close,high,low,volume\n"
            "2026-09-15,1,2,3,0.5,100\n",
            encoding="utf-8")
    if with_5m:
        (src / "market" / "5m.csv").write_text(
            "date,datetime,open,close,high,low,volume\n"
            "2026-09-15,2026-09-15 09:35,1,2,3,0.5,100\n",
            encoding="utf-8")
    return src


def test_create_and_load_intraday_roundtrip(tmp_path):
    src = _make_src(tmp_path)
    root = tmp_path / "snaps"
    SnapshotManager(root=root).create(
        snapshot_id="SNAP-P2-5M", source_dir=src, dataset_name="t")
    loader = SnapshotLoader(root=root)
    bars = loader.load_market_data("SNAP-P2-5M", granularity="5m")
    assert bars[0]["date"] == "2026-09-15"
    assert bars[0]["datetime"] == "2026-09-15 09:35"
    assert bars[0]["close"] == 2.0


def test_load_default_granularity_reads_daily(tmp_path):
    src = _make_src(tmp_path)
    root = tmp_path / "snaps"
    SnapshotManager(root=root).create(
        snapshot_id="SNAP-P2-1D", source_dir=src, dataset_name="t")
    loader = SnapshotLoader(root=root)
    bars = loader.load_market_data("SNAP-P2-1D")
    assert bars[0]["date"] == "2026-09-15"
    assert "datetime" not in bars[0]


def test_load_intraday_missing_file_raises(tmp_path):
    src = _make_src(tmp_path, with_5m=False)
    root = tmp_path / "snaps"
    SnapshotManager(root=root).create(
        snapshot_id="SNAP-P2-NO5M", source_dir=src, dataset_name="t")
    loader = SnapshotLoader(root=root)
    with pytest.raises(SnapshotIntegrityError, match=r"market/5m\.csv"):
        loader.load_market_data("SNAP-P2-NO5M", granularity="5m")


def test_missing_file_exception_type_same_for_daily_and_intraday(tmp_path):
    root = tmp_path / "snaps"
    loader = SnapshotLoader(root=root)
    daily_err = intraday_err = None
    try:
        loader.load_market_data("SNAP-GHOST", granularity="1d")
    except Exception as e:  # noqa: BLE001
        daily_err = e
    try:
        loader.load_market_data("SNAP-GHOST", granularity="5m")
    except Exception as e:  # noqa: BLE001
        intraday_err = e
    assert daily_err is not None and intraday_err is not None
    assert type(daily_err) is type(intraday_err)


def test_load_invalid_granularity_raises(tmp_path):
    loader = SnapshotLoader(root=tmp_path)
    with pytest.raises(ValueError, match="granularity"):
        loader.load_market_data("SNAP-X", granularity="1m")


def test_create_with_granularity_requires_matching_csv(tmp_path):
    src = _make_src(tmp_path, with_daily=False, with_5m=True)
    root = tmp_path / "snaps"
    mgr = SnapshotManager(root=root)
    snap = mgr.create(snapshot_id="SNAP-P2-G5M", source_dir=src,
                      dataset_name="t", granularity="5m")
    assert snap.snapshot_id == "SNAP-P2-G5M"
    # 缺对应文件时 create 必须拒绝
    src2 = _make_src(tmp_path / "case2", with_daily=True, with_5m=False)
    with pytest.raises(Exception, match="5m.csv"):
        mgr.create(snapshot_id="SNAP-P2-G5M-BAD", source_dir=src2,
                   dataset_name="t", granularity="5m")


def test_manifest_records_granularity(tmp_path):
    src = _make_src(tmp_path)
    root = tmp_path / "snaps"
    mgr = SnapshotManager(root=root)
    snap = mgr.create(snapshot_id="SNAP-P2-MG5M", source_dir=src,
                      dataset_name="t", granularity="5m")
    with open(root / "SNAP-P2-MG5M" / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["granularity"] == "5m"
    assert snap.granularity == "5m"
    assert mgr.load("SNAP-P2-MG5M").granularity == "5m"


def test_default_granularity_is_1d_in_manifest(tmp_path):
    src = _make_src(tmp_path)
    root = tmp_path / "snaps"
    mgr = SnapshotManager(root=root)
    mgr.create(snapshot_id="SNAP-P2-MG1D", source_dir=src, dataset_name="t")
    with open(root / "SNAP-P2-MG1D" / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["granularity"] == "1d"


def test_legacy_manifest_without_granularity_loads_as_1d(tmp_path):
    src = _make_src(tmp_path)
    root = tmp_path / "snaps"
    mgr = SnapshotManager(root=root)
    mgr.create(snapshot_id="SNAP-P2-LEGACY", source_dir=src, dataset_name="t")
    mpath = root / "SNAP-P2-LEGACY" / "manifest.json"
    with open(mpath, encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.pop("granularity", None)   # 模拟旧版 manifest
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    assert mgr.load("SNAP-P2-LEGACY").granularity == "1d"
    assert SnapshotLoader(root=root).load("SNAP-P2-LEGACY").granularity == "1d"
