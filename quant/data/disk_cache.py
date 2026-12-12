"""quant/data/disk_cache.py

P1 Task2：JSON 磁盘缓存层（DataProvider 装饰器）。

设计要点：
  - 缓存键 = f"{delegate.provider_id}|{code}|{start}|{end}|{period}"，文件名 = sha256(key) 前 16 位
  - 存储 {cached_at, bars, request: ProviderRequest.__dict__}
  - 命中时 ProviderResult.request 是 dict（非 dataclass），这是已接受的设计
  - 原子写入：tempfile.mkstemp 创建私有 .tmp 再 os.replace
  - 损坏/缺字段：删除文件并重拉（自恢复）
  - bars 为空不写缓存
"""
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

from .provider import DataProvider, ProviderResult

log = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "home" / "data" / "cache" / "klines"

_REQUIRED_KEYS = ("cached_at", "bars", "request")


class DiskCachedProvider(DataProvider):
    """JSON 磁盘缓存 Provider 装饰器。"""

    def __init__(self, delegate: DataProvider, cache_dir=None, ttl_seconds: int = 86400):
        self._delegate = delegate
        self._dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
        self._ttl = ttl_seconds
        self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider_id(self) -> str:
        return f"disk_{self._delegate.provider_id}"

    @property
    def provider_version(self) -> str:
        return self._delegate.provider_version

    def _path_for(self, key: str) -> Path:
        return self._dir / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] + ".json")

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        key = f"{self._delegate.provider_id}|{code}|{start}|{end}|{period}"
        path = self._path_for(key)
        entry = self._read(path)
        if entry is not None and (time.time() - entry["cached_at"]) < self._ttl:
            return ProviderResult(bars=entry["bars"], request=entry["request"])
        result = self._delegate.fetch(code, start, end, period=period)
        if result.bars:
            request = result.request
            request_dict = dict(request) if isinstance(request, dict) else dict(request.__dict__)
            self._write(path, {
                "cached_at": time.time(),
                "bars": result.bars,
                "request": request_dict,
            })
        return result

    def _read(self, path: Path):
        if not path.exists():
            return None

        def _decode_entry():
            entry = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entry, dict) or any(
                key not in entry for key in _REQUIRED_KEYS
            ):
                raise ValueError("cache entry missing required keys")
            return entry

        try:
            entry = _decode_entry()
        except Exception as e:
            log.warning("[disk_cache] 缓存损坏 %s: %s，删除并重拉", path, e)
            with contextlib.suppress(OSError):
                path.unlink()
            return None
        else:
            return entry

    def _write(self, path: Path, entry: dict) -> None:
        fd, tmp_name = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=path.parent
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            tmp.replace(path)
        except OSError as e:
            log.warning("[disk_cache] 缓存写入失败 %s: %s，忽略（不影响取数）", path, e)
            with contextlib.suppress(OSError):
                tmp.unlink()
