"""Re-import 2w lianban backtest pools with full member rows + since/dump pct."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.app_server import POOL_P  # noqa: E402
from quant.pool.lianban_backtest import import_lianban_backtest_pools  # noqa: E402
from quant.pool.store import PoolStore  # noqa: E402

t0 = time.time()
store = PoolStore(POOL_P)
result = import_lianban_backtest_pools(store, days=14, enrich_metrics=True)
print(json.dumps({
    "ok": result.get("ok"),
    "start": result.get("start"),
    "end": result.get("end"),
    "asof_end": result.get("asof_end"),
    "n_days": result.get("n_days"),
    "n_union": result.get("n_union"),
    "day_counts": result.get("day_counts"),
    "sec": round(time.time() - t0, 1),
}, ensure_ascii=False, indent=2))

day = store.get("bt_lianban_20261204")
rows = (day.get("resolved") or {}).get("member_rows") or []
print("sample 2026-12-04", json.dumps(rows[:3], ensure_ascii=False, indent=2))
