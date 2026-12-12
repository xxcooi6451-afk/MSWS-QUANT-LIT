"""Runtime collaborators exposed through the BacktestService compatibility view."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from quant.common.logging import log_event as log_event

# Load core module from deploy directory
_deploy_dir = Path(__file__).resolve().parents[2] / "deploy"
_core_path = _deploy_dir / "core.py"
_core_spec = importlib.util.spec_from_file_location("core", _core_path)
if _core_spec is None or _core_spec.loader is None:
    raise RuntimeError("Failed to load core module spec")
_core = importlib.util.module_from_spec(_core_spec)
_core_spec.loader.exec_module(_core)

# Expose core functions
norm_code: Any = _core.norm_code
tencent_klines: Any = _core.tencent_klines
tencent_quotes: Any = _core.tencent_quotes


def _jd(path: str, default: Any = None) -> Any:
    """Load JSON file with default fallback."""
    path_obj = Path(path)
    if not path_obj.exists():
        return default
    try:
        return json.loads(path_obj.read_text(encoding="utf-8"))
    except Exception:
        return default


def _js(path: str, data: Any) -> None:
    """Write JSON file."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    path_obj.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

# Other runtime collaborators can be added here
__all__ = ["norm_code", "tencent_klines", "tencent_quotes", "_jd", "_js", "log_event"]
