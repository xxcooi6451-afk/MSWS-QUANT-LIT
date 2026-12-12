"""Provider registry and factory contracts for the split provider package."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..registry import ProviderEntry, ProviderRegistry
from .akshare import AKShareProvider as AkshareProvider
from .rds import RdsProvider, default_rds_instances
from .tencent import TencentProvider
from .tushare import TuShareProvider as TushareProvider

if TYPE_CHECKING:
    from .base import DataProvider

__all__ = ["ProviderEntry", "ProviderRegistry", "create_feed_provider"]


def create_feed_provider(
    name: str, *, min_interval_sec: float = 0.0
) -> DataProvider | None:
    """Create one feed provider while keeping DataFeed free of concrete imports."""
    if name == "akshare":
        return AkshareProvider(min_interval_sec=min_interval_sec)
    if name == "tushare":
        return TushareProvider(min_interval_sec=min_interval_sec)
    if name == "tencent":
        return TencentProvider(min_interval_sec=min_interval_sec)
    if name in ("tdx", "tdx_local"):
        from .tdx_local import TdxLocalProvider

        return TdxLocalProvider(min_interval_sec=min_interval_sec)
    if name in ("rds", "rds_promax"):
        cfg = default_rds_instances().get(name)
        if cfg:
            return RdsProvider(
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                name=name,
                verify=cfg["verify"],
                min_time_mode=cfg.get("min_time_mode", "date"),
                use_pro_bar=cfg.get("use_pro_bar", False),
                min_interval_sec=min_interval_sec,
            )
    return None
