"""结构化日志（F03）。

PIT / Execution / Integrity / Reproducibility 出错时，
日志至少包含 run_id / module / event / simulation_time。

禁止 `except Exception: pass` 吞错——调用方捕获后必须 log_event 并 raise。
"""
from __future__ import annotations

import json
import logging

_logger = logging.getLogger("quant")

_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def log_event(
    *,
    level: str,
    module: str,
    event: str,
    run_id: str | None = None,
    simulation_time: str | None = None,
    **fields,
) -> None:
    """输出一条结构化 JSON 日志。

    level 取 debug/info/warning/error/critical，未知值按 info 处理。
    """
    record = {
        "module": module,
        "event": event,
        "run_id": run_id,
        "simulation_time": simulation_time,
        **fields,
    }
    _logger.log(_LEVELS.get(str(level).lower(), logging.INFO),
                json.dumps(record, ensure_ascii=False, default=str))
