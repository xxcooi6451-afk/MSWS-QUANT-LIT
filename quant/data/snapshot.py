"""P0-02 DataSnapshot（IFC-R3 §3.1 / P0 实施文档 §2）。

Snapshot = 某一时点的完整数据快照（市场数据 + 元数据）。
规则：
  - 一次写入、永不修改；更新 = 新 snapshot_id
  - 回测只接受 snapshot_id，由 SnapshotLoader 解析为内存数据集
  - 禁止回测代码直接联网取数

物理布局（P0 实施文档 §2.2）：
  data/snapshots/{snapshot_id}/
    manifest.json       — DataSnapshot 序列化 + 文件清单
    market/daily.csv   — date,open,close,high,low,volume
    meta/security.csv  — code,name,listing_date,delisting_date,exchange
    checksum.sha256    — 目录整体 SHA-256
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..common.errors import SnapshotError, SnapshotIntegrityError
from ..db import now_shanghai
from .bars import is_intraday, validate_granularity

__all__ = [
    "DataSnapshot",
    "SnapshotError",
    "SnapshotIntegrityError",
    "SnapshotManager",
    "SnapshotLoader",
    "DEFAULT_SNAPSHOT_ROOT",
]

# ── 根路径 ───────────────────────────────────────────────────────────────────

# 默认快照根目录（可通过环境变量或构造函数覆盖）
DEFAULT_SNAPSHOT_ROOT = Path(__file__).resolve().parents[2] / "data" / "snapshots"


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DataSnapshot:
    """数据快照元数据（IFC §3.1）。snapshot_id 为全局唯一标识。"""
    snapshot_id: str
    dataset_name: str
    dataset_version: str
    source: str                               # tencent / csv / ...
    created_at: str = field(default_factory=now_shanghai)
    effective_start: str = ""                 # YYYY-MM-DD
    effective_end: str = ""                  # YYYY-MM-DD
    timezone: str = "Asia/Shanghai"
    checksum: str = ""                       # SHA-256（目录整体）
    checksum_version: int = 1                 # v1=仅内容；v2=路径+大小+内容
    record_count: int = 0
    granularity: str = "1d"                   # bar 粒度（旧 manifest 缺省 = 1d）


# ── 异常 ─────────────────────────────────────────────────────────────────────
# SnapshotError 统一为 quant.common.errors.SnapshotIntegrityError 的 alias（§3.1 兼容）


# ── Manifest 序列化 ──────────────────────────────────────────────────────────

def _snapshot_to_manifest(snap: DataSnapshot, files: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **dataclass_to_dict(snap),
        "files": files,
    }


def _manifest_to_snapshot(manifest: dict[str, Any]) -> DataSnapshot:
    kw = {k: v for k, v in manifest.items()
          if k in DataSnapshot.__dataclass_fields__}
    return DataSnapshot(**kw)


def dataclass_to_dict(dc: Any) -> dict[str, Any]:
    return {f: getattr(dc, f) for f in dc.__dataclass_fields__}


# ── SnapshotManager ───────────────────────────────────────────────────────────

class SnapshotManager:
    """创建 DataSnapshot（一次性写入，物理快照不可修改）。

    使用方式（M0 手动触发）：
        mgr = SnapshotManager()
        snap = mgr.create(source_dir="data/raw/20260908",
                          snapshot_id="SNAP-20260908-001",
                          dataset_name="A股日线",
                          dataset_version="20260908")
    """

    def __init__(self, root: Path | str | None = None, db_path: Any | None = None):
        self.root = Path(root) if root else DEFAULT_SNAPSHOT_ROOT
        # M1：可选 SQLite 登记（SnapshotStore）。不传 db_path 则仅落盘文件。
        self._db_path = db_path

    @staticmethod
    def _validate_snapshot_id(snapshot_id: str) -> str:
        value = str(snapshot_id or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
            raise SnapshotError(f"非法 snapshot_id: {snapshot_id!r}")
        return value

    @staticmethod
    def _validate_manifest_id(manifest: dict[str, Any], snapshot_id: str) -> None:
        if manifest.get("snapshot_id") != snapshot_id:
            raise SnapshotError(
                "manifest snapshot_id 与请求不一致，已拒绝路径重定向"
            )

    def create(self,
               snapshot_id: str,
               source_dir: Path | str,
               dataset_name: str = "",
               dataset_version: str = "",
               source: str = "csv",
               effective_start: str = "",
               effective_end: str = "",
               record_count: int = 0,
               granularity: str = "1d") -> DataSnapshot:
        """从源目录创建快照。

        Args:
            snapshot_id: 快照 ID，如 SNAP-20260908-001
            source_dir: 含 market/daily.csv 和 meta/security.csv 的目录
            dataset_name: 数据集名称
            dataset_version: 数据版本
            source: 数据来源标识
            effective_start/end: 数据有效区间（YYYY-MM-DD）
            record_count: 记录总数

        Returns:
            DataSnapshot 实例

        Raises:
            SnapshotError: source_dir 不完整或 checksum 校验失败
        """
        dest = self.path(snapshot_id)
        src = Path(source_dir)
        self._validate_source_dir(src, snapshot_id, granularity=granularity)

        if dest.exists():
            raise SnapshotError(
                f"Snapshot {snapshot_id} 已存在（快照不可修改，更新请用新 ID）"
            )

        # 复制目录
        dest.mkdir(parents=True, exist_ok=False)
        shutil.copytree(src / "market", dest / "market", dirs_exist_ok=True)
        if (src / "meta").exists():
            shutil.copytree(src / "meta", dest / "meta", dirs_exist_ok=False)
        elif (src / "meta" / "security.csv").exists():
            (dest / "meta").mkdir(parents=True, exist_ok=True)

        # 计算 checksum
        checksum = self._compute_directory_checksum(dest, version=2)

        # 写 manifest
        files = self._list_files(dest)
        manifest = {
            "snapshot_id": snapshot_id,
            "dataset_name": dataset_name,
            "dataset_version": dataset_version,
            "source": source,
            "created_at": now_shanghai(),
            "effective_start": effective_start,
            "effective_end": effective_end,
            "timezone": "Asia/Shanghai",
            "checksum": checksum,
            "checksum_version": 2,
            "record_count": record_count,
            "granularity": validate_granularity(granularity),
            "files": files,
        }
        manifest_path = dest / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        # 写 checksum
        with (dest / "checksum.sha256").open("w", encoding="utf-8") as f:
            f.write(checksum)

        snap = _manifest_to_snapshot(manifest)
        if self._db_path:
            from ..store.snapshot_store import SnapshotStore
            SnapshotStore(self._db_path).register(snap)
        return snap

    def path(self, snapshot_id: str) -> Path:
        """快照物理目录路径。"""
        snapshot_id = self._validate_snapshot_id(snapshot_id)
        path = self.root / snapshot_id
        # resolve() also catches an existing direct-child symlink that points
        # outside the snapshot root. The returned path keeps legacy semantics.
        if path.resolve().parent != self.root.resolve():
            raise SnapshotError(f"snapshot_id 路径越界: {snapshot_id!r}")
        return path

    def verify(self, snapshot_id: str) -> bool:
        """独立公开的完整性校验（F04）。

        - 快照不存在 → SnapshotIntegrityError
        - checksum 不匹配 → SnapshotIntegrityError
        - 通过 → True
        """
        snap_dir = self.path(snapshot_id)
        manifest_path = snap_dir / "manifest.json"
        if not manifest_path.exists():
            raise SnapshotError(f"快照不存在: {snapshot_id}（路径: {snap_dir}）")
        with manifest_path.open(encoding="utf-8") as f:
            manifest = json.load(f)
        self._validate_manifest_id(manifest, snapshot_id)
        expected = manifest.get("checksum", "")
        if expected:
            version = int(manifest.get("checksum_version", 1) or 1)
            actual = self._compute_directory_checksum(snap_dir, version=version)
            if actual != expected:
                raise SnapshotError(
                    f"Snapshot {snapshot_id} checksum 不匹配\n"
                    f"  期望: {expected}\n"
                    f"  实际: {actual}\n"
                    f"  数据可能已损坏或被篡改（IFC §10 禁止修改快照）"
                )
        return True

    def load(self, snapshot_id: str) -> DataSnapshot:
        """读取快照元数据。必须先过 verify()。"""
        self.verify(snapshot_id)
        with (self.path(snapshot_id) / "manifest.json").open(encoding="utf-8") as f:
            manifest = json.load(f)
        self._validate_manifest_id(manifest, snapshot_id)
        return _manifest_to_snapshot(manifest)

    def _validate_source_dir(self, src: Path, snapshot_id: str,
                             granularity: str = "1d") -> None:
        if not src.exists():
            raise SnapshotError(f"源目录不存在: {src}")
        if is_intraday(granularity):
            market_csv = src / "market" / f"{validate_granularity(granularity)}.csv"
            if not market_csv.exists():
                raise SnapshotError(
                    f"源目录缺少 market/{granularity}.csv（Snapshot {snapshot_id}）"
                )
            return
        market_csv = src / "market" / "daily.csv"
        if not market_csv.exists():
            raise SnapshotError(
                f"源目录缺少 market/daily.csv（Snapshot {snapshot_id}）"
            )

    def _list_files(self, root: Path) -> list[dict[str, Any]]:
        """返回快照目录内的文件清单（含相对路径和 SHA-256）。"""
        files: list[dict[str, Any]] = []
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                full = Path(dirpath) / fname
                rel = full.relative_to(root)
                sha = self._file_sha256(full)
                files.append({
                    "path": str(rel),
                    "size": full.stat().st_size,
                    "sha256": sha,
                })
        return files

    @staticmethod
    def _compute_directory_checksum(root: Path, version: int = 1) -> str:
        """Directory checksum.

        v1 is retained only to verify historical snapshots. v2 includes the
        relative path and file size, so renaming or swapping files changes the
        checksum, and sorts traversal deterministically across filesystems.
        """
        hasher = hashlib.sha256()
        if version >= 2:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames.sort()
                for fname in sorted(filenames):
                    if fname in ("checksum.sha256", "manifest.json"):
                        continue
                    fpath = Path(dirpath) / fname
                    rel = fpath.relative_to(root).as_posix()
                    hasher.update(rel.encode("utf-8"))
                    hasher.update(b"\0")
                    hasher.update(str(fpath.stat().st_size).encode("ascii"))
                    hasher.update(b"\0")
                    hasher.update(fpath.read_bytes())
                    hasher.update(b"\0")
            return hasher.hexdigest()

        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if fname in ("checksum.sha256", "manifest.json"):
                    continue  # 排除自身
                fpath = Path(dirpath) / fname
                hasher.update(fpath.read_bytes())
        return hasher.hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        hasher = hashlib.sha256()
        hasher.update(path.read_bytes())
        return hasher.hexdigest()


# ── SnapshotLoader ────────────────────────────────────────────────────────────

class SnapshotLoader:
    """加载 DataSnapshot 到内存（只读）。

    回测代码只使用 SnapshotLoader，不直接联网。
    """

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else DEFAULT_SNAPSHOT_ROOT

    def load(self, snapshot_id: str) -> DataSnapshot:
        """加载快照元数据 + 验证 checksum。

        Args:
            snapshot_id: 如 SNAP-20260908-001

        Returns:
            DataSnapshot 实例

        Raises:
            SnapshotError(SnapshotIntegrityError): 快照不存在或 checksum 不匹配
        """
        return SnapshotManager(root=self.root).load(snapshot_id)

    def _market_csv_path(self, snapshot_id: str, granularity: str) -> Path:
        filename = "daily.csv" if granularity == "1d" else f"{granularity}.csv"
        path = SnapshotManager(root=self.root).path(snapshot_id) / "market" / filename
        if not path.exists():
            raise SnapshotError(f"Snapshot {snapshot_id} 缺少 market/{filename}")
        return path

    def _read_raw_csv(self, path: Path) -> list[tuple[int, dict[str, str | None]]]:
        with path.open(encoding="utf-8", newline="") as csv_file:
            return list(enumerate(csv.DictReader(csv_file), start=2))

    def _normalize_columns(
        self,
        rows: list[tuple[int, dict[str, str | None]]],
        include_datetime: bool,
        required_fields: tuple[str, ...] = (),
    ) -> list[tuple[int, dict[str, str | None]]]:
        fields = ("date", "datetime", "open", "close", "high", "low") \
            if include_datetime else ("date", "open", "close", "high", "low")
        fields = tuple(dict.fromkeys((*fields, *required_fields)))
        for line, row in rows:
            for field_name in fields:
                value = row.get(field_name)
                if value is None or not str(value).strip():
                    raise SnapshotError(
                        f"Snapshot market CSV line {line} missing required field {field_name!r}"
                    )
        return rows

    @staticmethod
    def _parse_float(value: str | None, *, line: int, field: str) -> float:
        try:
            return float(value or 0.0)
        except (TypeError, ValueError) as exc:
            raise SnapshotError(
                f"Snapshot market CSV line {line} field {field!r} is not numeric: {value!r}"
            ) from exc

    def _cast_types(
        self, rows: list[tuple[int, dict[str, str | None]]], include_datetime: bool,
    ) -> list[dict[str, Any]]:
        bars: list[dict[str, Any]] = []
        for line, row in rows:
            bar: dict[str, Any] = {
                "date": str(row["date"]),
                "open": self._parse_float(row["open"], line=line, field="open"),
                "close": self._parse_float(row["close"], line=line, field="close"),
                "high": self._parse_float(row["high"], line=line, field="high"),
                "low": self._parse_float(row["low"], line=line, field="low"),
                "volume": self._parse_float(row.get("volume"), line=line, field="volume"),
            }
            # 多标的快照（行业/板块类数据）会带 code 列；必须保留，否则下游
            # provider 无法区分一根 bar 属于哪个标的，多标的快照会退化成
            # 「所有标的混在一起」。单标的快照没有该列，行为不变。
            code = row.get("code") or row.get("symbol")
            if code:
                bar["code"] = str(code)
            if include_datetime:
                bar["datetime"] = str(row["datetime"])
            # Optional in historical snapshots, but preserved for consumers
            # that explicitly require the complete raw mining panel.
            for field_name in ("vwap", "turnover"):
                if row.get(field_name) not in (None, ""):
                    bar[field_name] = self._parse_float(
                        row[field_name], line=line, field=field_name
                    )
            bars.append(bar)
        return bars

    @staticmethod
    def _validate_bars(bars: list[dict[str, Any]], include_datetime: bool) -> list[dict[str, Any]]:
        required: tuple[str, ...] = ("date", "open", "close", "high", "low", "volume")
        if include_datetime:
            required = ("date", "datetime", *required[1:])
        for bar in bars:
            if any(field not in bar for field in required):
                raise SnapshotError("Snapshot market data is missing required fields")
        return bars

    def load_market_data(
        self, snapshot_id: str, granularity: str = "1d",
        required_fields: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        """Load market bars for a validated snapshot granularity."""
        granularity = validate_granularity(granularity)
        include_datetime = is_intraday(granularity)
        path = self._market_csv_path(snapshot_id, granularity)
        rows = self._read_raw_csv(path)
        rows = self._normalize_columns(rows, include_datetime, required_fields)
        bars = self._cast_types(rows, include_datetime)
        return self._validate_bars(bars, include_datetime)

    def load_securities(self, snapshot_id: str) -> list[dict[str, Any]]:
        """加载证券列表（返回 Security 列表）。"""
        snap_dir = SnapshotManager(root=self.root).path(snapshot_id)
        sec_csv = snap_dir / "meta" / "security.csv"
        if not sec_csv.exists():
            return []   # P0：security.csv 可选
        with sec_csv.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return [
                {
                    "code": row["code"],
                    "name": row.get("name", ""),
                    "listing_date": row.get("listing_date", ""),
                    "delisting_date": row.get("delisting_date") or None,
                    "exchange": row.get("exchange", ""),
                }
                for row in reader
            ]

    def list_snapshots(self) -> Iterator[DataSnapshot]:
        """列举所有已创建的快照（按 manifest.created_at 降序，I1 修复：不依赖目录名约定）。"""
        if not self.root.exists():
            return
        snaps = []
        for snap_dir in self.root.iterdir():
            if not snap_dir.is_dir():
                continue
            try:
                snaps.append(self.load(snap_dir.name))
            except SnapshotError:
                continue
        snaps.sort(key=lambda s: s.created_at, reverse=True)
        yield from snaps
