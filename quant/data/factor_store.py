"""B 系列 ③：独立因子存储层。

物理布局（spec §3.1）：
  data/factor/{zoo}/{factor_id}.csv     # index=date, columns=symbol
  data/factor/manifest.json             # 因子清单 + 每因子 SHA-256

约定：
  - 宽表 index=date（DatetimeIndex）、columns=symbol（str）。
  - 零网络，纯本地文件 I/O（不变量 I-B-3）。
  - load 时默认校验 manifest 与文件 checksum 一致（I-B-4）。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..common.errors import FactorStoreError

# 默认因子根目录（可用环境变量 QUANT_FACTOR_ROOT 覆盖）
DEFAULT_FACTOR_ROOT = Path(__file__).resolve().parents[2] / "data" / "factor"


@dataclass(frozen=True)
class FactorRecord:
    """单个因子的清单元数据。"""
    zoo: str
    id: str
    class_: str = ""
    prep: str = ""
    checksum: str = ""
    created_at: str = ""
    rows: int = 0
    cols: int = 0
    meta: dict[str, object] = field(default_factory=dict)


def _resolve_root(root: Path | str | None) -> Path:
    if root is None:
        env = os.environ.get("QUANT_FACTOR_ROOT")
        base = Path(env) if env else DEFAULT_FACTOR_ROOT
        return Path(base)
    return Path(root)


def _manifest_path(root: Path) -> Path:
    return root / "manifest.json"


def _empty_manifest() -> dict:
    return {"factors": {}}


def _read_manifest(root: Path) -> dict:
    mpath = _manifest_path(root)
    if not mpath.exists():
        return _empty_manifest()
    try:
        return json.loads(mpath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _empty_manifest()


def _write_manifest(root: Path, manifest: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _manifest_path(root).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_to_record(zoo: str, factor_id: str, frame: pd.DataFrame,
                     checksum: str, meta: dict | None) -> FactorRecord:
    meta = meta or {}
    return FactorRecord(
        zoo=zoo,
        id=factor_id,
        class_=str(meta.get("class_", "")),
        prep=str(meta.get("prep", "")),
        checksum=checksum,
        rows=int(frame.shape[0]),
        cols=int(frame.shape[1]),
        meta=dict(meta),
    )


def _record_to_json(rec: FactorRecord, meta: dict) -> dict:
    return {
        "zoo": rec.zoo,
        "id": rec.id,
        "class_": rec.class_,
        "prep": rec.prep,
        "checksum": rec.checksum,
        "created_at": rec.created_at,
        "rows": rec.rows,
        "cols": rec.cols,
        "meta": meta or None,
    }


def _save(zoo: str, factor_id: str, frame: pd.DataFrame, *,
          meta: dict | None, root: Path, created_at: str) -> FactorRecord:
    zoo_dir = root / zoo
    zoo_dir.mkdir(parents=True, exist_ok=True)
    csv_path = zoo_dir / f"{factor_id}.csv"
    frame.to_csv(csv_path, encoding="utf-8")

    checksum = _file_sha256(csv_path)
    rec = _frame_to_record(zoo, factor_id, frame, checksum, meta)
    rec = FactorRecord(**{**rec.__dict__, "created_at": created_at})

    manifest = _read_manifest(root)
    manifest["factors"][f"{zoo}/{factor_id}"] = _record_to_json(rec, meta)
    _write_manifest(root, manifest)
    return rec


def store_factor(zoo: str, factor_id: str, frame: pd.DataFrame, *,
                 meta: dict | None = None,
                 root: Path | str | None = None) -> FactorRecord:
    """宽表落盘为 CSV，并更新 manifest（含 SHA-256 校验和）。"""
    base = _resolve_root(root)
    base.mkdir(parents=True, exist_ok=True)
    from ..db import now_shanghai
    return _save(zoo, factor_id, frame, meta=meta, root=base,
                 created_at=now_shanghai())


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_factor(zoo: str, factor_id: str, *, root: Path | str | None = None) -> pd.DataFrame:
    """读回宽表（index=date, columns=symbol）。

    文件缺失、manifest 缺少/为空 checksum 记录，或 checksum 与文件实际
    SHA-256 不一致 → FactorStoreError。
    """
    base = _resolve_root(root)
    csv_path = base / zoo / f"{factor_id}.csv"
    if not csv_path.exists():
        raise FactorStoreError(f"因子不存在: {zoo}/{factor_id}（文件缺失: {csv_path}）")

    manifest = _read_manifest(base)
    record = manifest.get("factors", {}).get(f"{zoo}/{factor_id}")
    expected = (record or {}).get("checksum", "")
    if not record or not expected:
        raise FactorStoreError(
            f"因子 {zoo}/{factor_id} manifest 缺少 checksum 记录，拒绝返回数据\n"
            f"  manifest 该因子记录存在: {record is not None}\n"
            f"  checksum 字段: {expected!r}\n"
            f"  数据可能已被篡改或清单损坏"
        )
    actual = _file_sha256(csv_path)
    if expected != actual:
        raise FactorStoreError(
            f"因子 {zoo}/{factor_id} checksum 不匹配\n"
            f"  期望: {expected}\n"
            f"  实际: {actual}\n"
            f"  数据可能已损坏或被篡改"
        )
    return _load_csv(csv_path)


def has_factor(zoo: str, factor_id: str, *, root: Path | str | None = None) -> bool:
    """判断因子 CSV 文件是否存在（不校验 manifest checksum）。"""
    return _resolve_root(root).joinpath(zoo, f"{factor_id}.csv").exists()


def list_factors(*, root: Path | str | None = None) -> list[FactorRecord]:
    """列出 manifest 中的全部因子记录（按 zoo/id 升序）。root 缺省回退默认目录。"""
    base = _resolve_root(root)
    manifest = _read_manifest(base)
    records = [
        FactorRecord(
            zoo=data.get("zoo", ""),
            id=data.get("id", ""),
            class_=data.get("class_", ""),
            prep=data.get("prep", ""),
            checksum=data.get("checksum", ""),
            created_at=data.get("created_at", ""),
            rows=int(data.get("rows", 0)),
            cols=int(data.get("cols", 0)),
            meta=dict(data.get("meta") or {}),
        )
        for data in manifest.get("factors", {}).values()
    ]
    records.sort(key=lambda r: (r.zoo, r.id))
    return records


def backfill_incremental(zoo: str, factor_id: str, new_frame: pd.DataFrame, *,
                         root: Path | str | None = None) -> int:
    """以 index(date) 去重增量并入，返回新增行数。

    列集合与已存不一致 → FactorStoreError（拒绝合并，I-B-1）。已存行优先，
    新表独有日期追加；结果写回并更新 manifest。
    """
    base = _resolve_root(root)
    base.mkdir(parents=True, exist_ok=True)

    new = new_frame[~new_frame.index.duplicated(keep="first")]

    existing_path = base / zoo / f"{factor_id}.csv"
    if not existing_path.exists():
        added = int(new.shape[0])
        from ..db import now_shanghai
        _save(zoo, factor_id, new, meta=None, root=base,
              created_at=now_shanghai())
        return added

    existing = _load_csv(existing_path)
    if set(existing.columns) != set(new.columns):
        raise FactorStoreError(
            f"因子 {zoo}/{factor_id} columns 不一致，拒绝合并\n"
            f"  已存列: {list(existing.columns)}\n"
            f"  新表列: {list(new.columns)}"
        )

    extra = new[~new.index.isin(existing.index)]
    added = int(extra.shape[0])
    if added:
        merged = pd.concat([existing, extra]).sort_index()
        from ..db import now_shanghai
        _save(zoo, factor_id, merged, meta=None, root=base,
              created_at=now_shanghai())
    return added


def load_factor_panel(factor_name, *, root=None):
    """Load factor panel by name (supports zoo/name or zoo.name format).

    If only name provided (e.g. momentum_105), search in generated zoo.
    """
    base = _resolve_root(root)

    # Parse zoo and factor_id
    if '/' in factor_name:
        zoo, factor_id = factor_name.split('/', 1)
    elif '.' in factor_name:
        zoo, factor_id = factor_name.split('.', 1)
    else:
        # Default to generated zoo
        zoo = 'generated'
        factor_id = factor_name

    # Try loading
    try:
        return load_factor(zoo, factor_id, root=base)
    except FactorStoreError as e:
        # If not found, search all zoos
        records = list_factors(root=base)
        for rec in records:
            if rec.id == factor_id or f'{rec.zoo}/{rec.id}' == factor_name or f'{rec.zoo}.{rec.id}' == factor_name:
                return load_factor(rec.zoo, rec.id, root=base)
        raise FactorStoreError(f'Factor not found: {factor_name}') from e


def load_price_panel(symbols, start=None, end=None, period="1d", root=None):
    """Load price panel for given symbols using CSV provider.

    Returns DataFrame with dates as index and symbols as columns (close prices).
    """
    # Use CSV provider to load price data
    from pathlib import Path

    from .providers.csv import CsvProvider

    # Default snapshot root
    if root is None:
        root = Path(__file__).resolve().parents[2] / "data" / "snapshots"
    else:
        root = Path(root)

    provider = CsvProvider(snapshot_root=root)

    panels = {}
    for symbol in symbols:
        result = provider.fetch(symbol, start or "2020-01-01", end or "2030-01-01", period=period)
        if result.bars:
            # Extract close prices
            dates = [b["date"] for b in result.bars]
            closes = [b["close"] for b in result.bars]
            panels[symbol] = pd.Series(closes, index=pd.to_datetime(dates), name=symbol)

    if not panels:
        return pd.DataFrame()

    return pd.DataFrame(panels).sort_index()
