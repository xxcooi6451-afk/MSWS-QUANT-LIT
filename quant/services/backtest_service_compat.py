"""Legacy constants, helpers, and re-exports kept out of the thin facade."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant import run_service as run_service
from quant.backtest.attribution import AttributionEngine as AttributionEngine
from quant.backtest.known_biases import build_known_biases as build_known_biases
from quant.backtest.performance import PerformanceEngine as PerformanceEngine
from quant.backtest.strategy import generate_signals as generate_signals
from quant.engine_v2 import run_next_open as run_next_open
from quant.policies import CostPolicy as CostPolicy
from quant.policies import ExecutionPolicy as ExecutionPolicy
from quant.services import backtest_service_config as _config
from quant.services.backtest_service_config import (
    bars_sha256 as _bars_sha256,
)
from quant.services.backtest_service_config import (
    bars_sha256 as bars_sha256,
)
from quant.services.backtest_service_config import (
    bars_to_panel as _bars_to_panel,
)
from quant.services.backtest_service_config import (
    bars_to_panel as bars_to_panel,
)
from quant.services.backtest_service_config import (
    derive_seed as _derive_seed,
)
from quant.services.backtest_service_config import (
    derive_seed as derive_seed,
)

# Re-export functions from backtest_service_config for test compatibility
from quant.services.backtest_service_config import (
    map_frontend_params as map_frontend_params,
)
from quant.services.backtest_service_config import (
    normalize_config as _normalize_config,
)
from quant.services.backtest_service_config import (
    normalize_config as normalize_config,
)
from quant.services.backtest_service_config import (
    parameter_hash as _parameter_hash,
)
from quant.services.backtest_service_config import (
    parameter_hash as parameter_hash,
)
from quant.services.backtest_service_config import (
    resolve_enforce_t1 as resolve_enforce_t1,
)
from quant.services.backtest_service_config import (
    resolve_price_limit_policy as resolve_price_limit_policy,
)
from quant.services.backtest_service_entrypoints import (
    render_unified_dashboard as render_unified_dashboard,
)
from quant.services.backtest_service_entrypoints import (
    run_walk_forward as run_walk_forward,
)
from quant.services.backtest_service_entrypoints import (
    run_with_attribution as run_with_attribution,
)

# Re-export _core from runtime for test compatibility
from quant.services.backtest_service_runtime import _core as _core

ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = ROOT / "deploy"
RUNS_D = DEPLOY_DIR / "runs"
DB_PATH = DEPLOY_DIR / "backtest.db"
SETTINGS_P = DEPLOY_DIR / "data" / "settings.json"
ALLOWED_DATA_SOURCES = _config.ALLOWED_DATA_SOURCES

__all__ = [
    "run_service",
    "AttributionEngine",
    "build_known_biases",
    "PerformanceEngine",
    "generate_signals",
    "run_next_open",
    "CostPolicy",
    "ExecutionPolicy",
    "render_unified_dashboard",
    "run_walk_forward",
    "run_with_attribution",
    "map_frontend_params",
    "resolve_enforce_t1",
    "resolve_price_limit_policy",
    "parameter_hash",
    "_parameter_hash",
    "bars_sha256",
    "_bars_sha256",
    "bars_to_panel",
    "_bars_to_panel",
    "derive_seed",
    "_derive_seed",
    "normalize_config",
    "_normalize_config",
    "_core",
]


def _jd(path: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load JSON file with default fallback.

    Raises:
        json.JSONDecodeError: If the file exists but contains invalid JSON.
        OSError: If the file cannot be read.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        return default if default is not None else {}
    return json.loads(path_obj.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _perf_to_dict(m: Any) -> dict[str, Any]:
    """PerformanceMetrics → dict（前端兼容格式）。"""
    return {
        "total_return": m.total_return,
        "annual_return": m.annual_return,
        "max_drawdown": m.max_drawdown,
        "sharpe": m.sharpe,
        "win_rate": m.win_rate,
        "days": m.days,
        "final_value": m.final_value,
        "benchmark_return": m.benchmark_return,
    }
