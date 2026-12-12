"""quant/backtest/legacy_engine.py

M3：legacy same_bar_close 引擎退役标记（MIG §4 / 路线图 Phase 3）。

本模块是 deploy/core.py run_engine 的只读封装：
  - 语义冻结于 M-1 基线（IFC §10：禁止修改行为）
  - 仅供 Golden 基线测试与双轨 diff 参照使用
  - 新回测一律使用 quant.engine_v2.run_next_open

直接调用 deploy/core.py 仍然有效（Golden 对账依赖），
本模块仅为「legacy 已退役」提供单一的、可审计的引用入口。
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy"))

import core as _core  # noqa: E402

LEGACY_STATUS = "DEPRECATED_REFERENCE_ONLY"
"""legacy 引擎状态：仅作 Golden 参照基线，不再接收新回测流量。"""


def run_legacy(bars: Any, signals: Any, cash0: Any, fee: Any, slip: Any) -> Any:
    """same_bar_close 引擎（M-1 行为锚定，禁止修改语义）。

    .. deprecated:: V2.1
       legacy-v1 已冻结，仅供 Golden 基线参照；
       新回测请使用 quant.engine_v2.run_next_open。
    """
    warnings.warn(
        "run_legacy (same_bar_close) 已退役为 REFERENCE_ONLY；"
        "新回测请使用 engine_v2.run_next_open",
        DeprecationWarning,
        stacklevel=2,
    )
    return _core.run_engine(bars, signals, cash0, fee, slip)


def legacy_metrics(nav: Any, bench_nav: Any = None) -> Any:
    """legacy metrics（IFC §10 冻结，Golden 对账用）。"""
    return _core.metrics(nav, bench_nav)


__all__ = ["LEGACY_STATUS", "run_legacy", "legacy_metrics"]
