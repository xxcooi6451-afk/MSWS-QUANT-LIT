"""quant/store — 持久化层。"""

from .legacy_adapter import (
    BacktestRunRecord,
    LegacyArchiveError,
    LegacyBacktestAdapter,
    LegacyRunAdapter,
    open_legacy_adapter,
)
from .pit_store import (
    DataTypePolicy,
    PITRecord,
    PITStore,
    derive_available_time,
    normalize_record_available_time,
    pit_query,
)
from .run_store import RunStore, load_payload, save_payload
from .sector_db import load_name_code_map, resolve_lead_code
from .snapshot_store import SnapshotStore
from .trade_calendar import CN_HOLIDAYS, DEFAULT_CN_CALENDAR, TradeCalendar
from .universe_store import UniverseMember, UniverseStore

__all__ = [
    "RunStore",
    "save_payload",
    "load_payload",
    "BacktestRunRecord",
    "LegacyBacktestAdapter",
    "LegacyRunAdapter",
    "LegacyArchiveError",
    "open_legacy_adapter",
    "PITStore",
    "PITRecord",
    "DataTypePolicy",
    "pit_query",
    "derive_available_time",
    "normalize_record_available_time",
    "TradeCalendar",
    "DEFAULT_CN_CALENDAR",
    "CN_HOLIDAYS",
    "UniverseStore",
    "UniverseMember",
    "SnapshotStore",
    "load_name_code_map",
    "resolve_lead_code",
]
