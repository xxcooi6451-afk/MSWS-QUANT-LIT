"""quant — V2.1 量化回测包。

P0 实施文档 §1 目录结构：
  quant/
    data/       — DataSnapshot, PIT, DataProvider
    backtest/   — Context, Events, Engine, Integrity, Strategy, Performance
    store/      — RunStore, PITStore, LegacyAdapter
    services/   — BacktestService
    policies.py — CostPolicy, ExecutionPolicy
    exceptions.py — 异常层级
    lineage.py  — RunLineage
    universe.py — UniverseEngine
    engine_v2.py — Next-Open 回测引擎
    run_service.py — Run 生命周期服务

Subpackages load **lazily** (PEP 562).  Importing all of them eagerly cost
~2.5 s of wall clock on a cold interpreter (pandas + scipy + sklearn), and on
Windows ``spawn`` every worker process re-imports this package, so
parallelism paid that cost once per worker.  ``quant.backtest`` and
``from quant import backtest`` still work; they import on first access.
"""
from __future__ import annotations

import importlib
from typing import Any

"""vibe-trading quantitative engine package."""

__version__ = "13.0.0"

__all__ = ["__version__"]

# Subpackages that used to be imported eagerly. Kept for documentation and so
# ``dir(quant)`` still advertises them.
_SUBPACKAGES = (
    "backtest",
    "data",
    "exceptions",
    "lineage",
    "policies",
    "services",
    "store",
    "universe",
)


def __getattr__(name: str) -> Any:
    """Resolve ``quant.<name>`` by importing the module on first access."""
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        # Convert only "this submodule does not exist" into AttributeError; a
        # missing third-party dependency inside an existing module must surface.
        if getattr(exc, "name", None) != f"{__name__}.{name}":
            raise
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBPACKAGES))
