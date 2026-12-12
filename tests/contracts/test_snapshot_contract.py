"""P0-02 DataSnapshot 契约测试（IFC-R3 §3.1 / P0 实施文档 §2 / V2.1-P0 F04+F23）。

契约守护：
  1. 快照一次性创建、永不修改（幂等检查）
  2. checksum 校验失败 → SnapshotIntegrityError（PR-04：原 DataQualityError 已迁移）
  3. 加载路径封闭（只读 SnapshotLoader，不直连网络）
  4. manifest 序列化/反序列化往返无损
  5. verify() 独立公开、load() 必调 verify、path() 公开（PR-04 F23）
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.common.errors import SnapshotIntegrityError
from quant.data import (
    SnapshotError,
    SnapshotLoader,
    SnapshotManager,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

def _fake_market_csv(tmp_path: Path):
    market = tmp_path / "market"
    market.mkdir()
    csv_path = market / "daily.csv"
    csv_path.write_text(
        "date,open,close,high,low,volume\n"
        "2018-01-02,100.0,101.0,102.0,99.0,1000000\n"
        "2018-01-03,101.0,102.0,103.0,100.5,1100000\n",
        encoding="utf-8",
    )
    return csv_path


def _fake_security_csv(tmp_path: Path):
    meta = tmp_path / "meta"
    meta.mkdir()
    csv_path = meta / "security.csv"
    csv_path.write_text(
        "code,name,listing_date,delisting_date,exchange\n"
        "sh600519,贵州茅台,2001-08-27,,SH\n",
        encoding="utf-8",
    )
    return csv_path


# ── 创建契约 ─────────────────────────────────────────────────────────────────

class TestSnapshotCreation:
    """Snapshot 创建规则。"""

    def test_create_produces_snapshot_with_id(self, tmp_path):
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snapshots"
        mgr = SnapshotManager(root=snap_dir)
        snap = mgr.create(
            snapshot_id="SNAP-TEST-001",
            source_dir=tmp_path,
            dataset_name="测试数据集",
            dataset_version="v1",
            source="csv",
            effective_start="2018-01-01",
            effective_end="2018-01-03",
            record_count=2,
        )
        assert snap.snapshot_id == "SNAP-TEST-001"
        assert snap.dataset_name == "测试数据集"
        assert snap.source == "csv"
        assert snap.record_count == 2
        assert "checksum" in dataclass_to_dict(snap)
        assert len(snap.checksum) == 64  # SHA-256 hex

    def test_create_generates_manifest_json(self, tmp_path):
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-002", source_dir=tmp_path)
        manifest_path = snap_dir / "SNAP-TEST-002" / "manifest.json"
        assert manifest_path.exists()
        with open(manifest_path, encoding="utf-8") as f:
            m = json.load(f)
        assert m["snapshot_id"] == "SNAP-TEST-002"
        assert "files" in m
        assert m["timezone"] == "Asia/Shanghai"

    def test_create_generates_checksum_file(self, tmp_path):
        _fake_market_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-003", source_dir=tmp_path)
        cs_path = snap_dir / "SNAP-TEST-003" / "checksum.sha256"
        assert cs_path.exists()
        checksum = cs_path.read_text(encoding="utf-8").strip()
        assert len(checksum) == 64

    def test_duplicate_snapshot_id_raises(self, tmp_path):
        _fake_market_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-DUP", source_dir=tmp_path)
        with pytest.raises(SnapshotError, match="已存在"):
            mgr.create("SNAP-TEST-DUP", source_dir=tmp_path)

    def test_missing_daily_csv_raises(self, tmp_path):
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        with pytest.raises(SnapshotError, match="缺少 market/daily.csv"):
            mgr.create("SNAP-TEST-BAD", source_dir=tmp_path)


# ── 加载契约 ─────────────────────────────────────────────────────────────────

class TestSnapshotLoading:
    """Snapshot 加载规则。"""

    def test_load_returns_snapshot(self, tmp_path):
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-LOAD", source_dir=tmp_path)

        loader = SnapshotLoader(root=snap_dir)
        snap = loader.load("SNAP-TEST-LOAD")
        assert snap.snapshot_id == "SNAP-TEST-LOAD"
        assert snap.dataset_name == ""   # 空字符串为默认值

    def test_load_market_data(self, tmp_path):
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-DATA", source_dir=tmp_path)

        loader = SnapshotLoader(root=snap_dir)
        bars = loader.load_market_data("SNAP-TEST-DATA")
        assert len(bars) == 2
        assert bars[0]["date"] == "2018-01-02"
        assert bars[0]["close"] == 101.0
        assert "open" in bars[0]
        assert "high" in bars[0]
        assert "low" in bars[0]

    def test_load_securities(self, tmp_path):
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-SEC", source_dir=tmp_path)

        loader = SnapshotLoader(root=snap_dir)
        secs = loader.load_securities("SNAP-TEST-SEC")
        assert len(secs) == 1
        assert secs[0]["code"] == "sh600519"
        assert secs[0]["listing_date"] == "2001-08-27"
        assert secs[0]["delisting_date"] is None

    def test_load_nonexistent_raises(self, tmp_path):
        loader = SnapshotLoader(root=tmp_path)
        with pytest.raises(SnapshotError, match="快照不存在"):
            loader.load("SNONEXISTENT")


# ── Checksum 校验 ─────────────────────────────────────────────────────────────

class TestSnapshotChecksum:
    """IFC §10：快照不可修改。Checksum 校验是最后防线。"""

    def test_tampered_file_raises_integrity_error(self, tmp_path):
        """篡改快照内文件 → SnapshotIntegrityError（PR-04 统一异常口径）。"""
        _fake_market_csv(tmp_path)
        _fake_security_csv(tmp_path)
        snap_dir = tmp_path / "snap"
        mgr = SnapshotManager(root=snap_dir)
        mgr.create("SNAP-TEST-TAMPER", source_dir=tmp_path)

        tampered = snap_dir / "SNAP-TEST-TAMPER" / "market" / "daily.csv"
        tampered.write_text(
            "date,open,close,high,low,volume\n"
            "2018-01-02,100.0,999.0,102.0,99.0,1000000\n",
            encoding="utf-8",
        )

        loader = SnapshotLoader(root=snap_dir)
        with pytest.raises(SnapshotIntegrityError, match="checksum 不匹配"):
            loader.load("SNAP-TEST-TAMPER")


# ── PR-04 F23：verify 独立 / load 必调 verify / path 公开 ─────────────────────

def _make_source(tmp_path):
    src = tmp_path / "src"
    (src / "market").mkdir(parents=True, exist_ok=True)
    (src / "market" / "daily.csv").write_text(
        "date,open,high,low,close,volume\n2018-01-02,1,1,1,1,100\n",
        encoding="utf-8")
    return src


def _make_snapshot(tmp_path, snap_id="SNAP-T-001"):
    mgr = SnapshotManager(root=tmp_path / "snaps")
    mgr.create(snapshot_id=snap_id, source_dir=_make_source(tmp_path))
    return mgr


class TestSnapshotF23:
    """F23：verify 独立公开 / 缺失硬失败 / 篡改阻断 / load 必调 verify / 不可覆盖 / path 公开。"""

    def test_verify_is_public_and_passes(self, tmp_path):
        mgr = _make_snapshot(tmp_path)
        assert mgr.verify("SNAP-T-001") is True

    def test_verify_missing_snapshot_raises(self, tmp_path):
        mgr = SnapshotManager(root=tmp_path / "snaps")
        with pytest.raises(SnapshotIntegrityError):
            mgr.verify("SNAP-NOPE")

    def test_checksum_tamper_blocks_verify(self, tmp_path):
        mgr = _make_snapshot(tmp_path)
        daily = mgr.path("SNAP-T-001") / "market" / "daily.csv"
        daily.write_text("date,open,high,low,close,volume\n2018-01-02,9,9,9,9,900\n",
                         encoding="utf-8")
        with pytest.raises(SnapshotIntegrityError):
            mgr.verify("SNAP-T-001")

    def test_load_calls_verify_and_blocks_tampered(self, tmp_path):
        mgr = _make_snapshot(tmp_path)
        snap = mgr.load("SNAP-T-001")
        assert snap.snapshot_id == "SNAP-T-001"

        daily = mgr.path("SNAP-T-001") / "market" / "daily.csv"
        with open(daily, "a", encoding="utf-8") as f:
            f.write("2018-01-03,2,2,2,2,200\n")
        loader = SnapshotLoader(root=tmp_path / "snaps")
        with pytest.raises(SnapshotIntegrityError):
            loader.load("SNAP-T-001")

    def test_snapshot_not_overwritable(self, tmp_path):
        mgr = _make_snapshot(tmp_path)
        with pytest.raises(SnapshotIntegrityError):
            mgr.create(snapshot_id="SNAP-T-001", source_dir=_make_source(tmp_path))

    def test_path_is_public(self, tmp_path):
        mgr = _make_snapshot(tmp_path)
        p = mgr.path("SNAP-T-001")
        assert os.path.basename(p) == "SNAP-T-001"
        assert os.path.isdir(p)


# ── 辅助 ─────────────────────────────────────────────────────────────────────

def dataclass_to_dict(dc) -> dict:
    return {f: getattr(dc, f) for f in dc.__dataclass_fields__}
