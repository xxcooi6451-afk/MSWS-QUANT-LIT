
"""Core functions loaded from deploy/core.py for testing compatibility.

This module provides the _core attribute expected by tests that patch
quant.data.provider._core.tencent_klines and other core functions.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

# Re-exported so tests (and providers) can monkeypatch ``_core.urlopen``.
from urllib.request import Request, urlopen  # noqa: F401

# Load core module from deploy directory
_deploy_dir = Path(__file__).resolve().parents[3] / "deploy"
_core_path = _deploy_dir / "core.py"
_core_spec = importlib.util.spec_from_file_location("core", _core_path)
if _core_spec is None or _core_spec.loader is None:
    raise ImportError(f"Could not load core module from {_core_path}")
_core = importlib.util.module_from_spec(_core_spec)
_core_spec.loader.exec_module(_core)

# Expose core functions
norm_code = _core.norm_code
tencent_klines = _core.tencent_klines
tencent_quotes = _core.tencent_quotes
signals_ma = _core.signals_ma
signals_macd = _core.signals_macd
signals_rsi = _core.signals_rsi
signals_kdj = _core.signals_kdj
signals_boll = _core.signals_boll
run_engine = _core.run_engine
metrics = _core.metrics

__all__ = [
    "Request",
    "urlopen",
    "norm_code",
    "tencent_klines",
    "tencent_quotes",
    "signals_ma",
    "signals_macd",
    "signals_rsi",
    "signals_kdj",
    "signals_boll",
    "run_engine",
    "metrics",
]
