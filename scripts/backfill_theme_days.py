"""Backfill theme+concept day snapshots for recent ladder dates."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.app_server import POOL_P  # noqa: E402
from quant.pool.store import PoolStore  # noqa: E402
from quant.pool.theme_day import backfill_theme_days  # noqa: E402

days = int(sys.argv[1]) if len(sys.argv) > 1 else 14
force = "--force" in sys.argv
t0 = time.time()
store = PoolStore(POOL_P)
result = backfill_theme_days(store, days=days, force=force)
print(json.dumps({
    "ok": result.get("ok"),
    "n": result.get("n"),
    "sec": round(time.time() - t0, 1),
    "days": result.get("days"),
}, ensure_ascii=False, indent=2))
