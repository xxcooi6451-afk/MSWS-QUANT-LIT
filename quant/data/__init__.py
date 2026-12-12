"""quant/data — P0-02 DataSnapshot + P1 DataProvider 包。"""
from ..common.errors import SnapshotIntegrityError as SnapshotError
from ..exceptions import DataQualityError  # noqa: F401 re-export（兼容旧入口）
from .local_download import (
    DEFAULT_DOWNLOAD_CONFIG,
    DownloadConfig,
    download_and_verify,
    snapshot_id_for,
)
from .provider import (
    CachedProvider,
    CsvProvider,
    DataProvider,
    ProviderResult,
    TencentProvider,
    create_provider,
)
from .snapshot import (
    DataSnapshot,
    SnapshotLoader,
    SnapshotManager,
)

__all__ = [
    "DataSnapshot",
    "SnapshotManager",
    "SnapshotLoader",
    "SnapshotError",
    "DataQualityError",
    "DataProvider",
    "TencentProvider",
    "CsvProvider",
    "CachedProvider",
    "ProviderResult",
    "create_provider",
    "DownloadConfig",
    "DEFAULT_DOWNLOAD_CONFIG",
    "download_and_verify",
    "snapshot_id_for",
]
