"""Shared utility functions for the walk-forward engine."""
from __future__ import annotations

import calendar
import itertools
import json
import logging
import statistics
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _to_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def _add_months(value: date, months: int) -> date:
    """Add months while clamping to the last day of the target month."""
    import calendar
    year = value.year + (value.month - 1 + months) // 12
    month = (value.month - 1 + months) % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(value.day, last_day))


def _add_days(value: date, days: int) -> date:
    return value + timedelta(days=days)


def _grid_iter(grid: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = sorted(grid.keys())
    values = [grid[k] for k in keys]
    return [dict(zip(keys, combo, strict=False)) for combo in itertools.product(*values)]


def _grid_size(grid: dict[str, Sequence[Any]]) -> int:
    size = 1
    for values in grid.values():
        size *= len(values)
    return size


def _effective_n_trials(param_grid: dict[str, Sequence[Any]] | None, factor_search: bool) -> int:
    trials = _grid_size(param_grid) if param_grid else 1
    if factor_search:
        from quant.factors.mining.operators import OPERATORS
        trials *= max(1, len(OPERATORS))
    return max(1, trials)


def _mean(values: list[float]) -> float:
    return round(statistics.mean(values), 4) if values else 0.0


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 4) if values else 0.0


def _std(values: list[float]) -> float:
    return round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0


def _safe_strip(run: dict[str, Any]) -> dict[str, Any]:
    """Return a compact run payload for reports and persisted results."""
    return {
        "metrics": run.get("metrics", {}),
        "trades_count": len(run.get("trades", [])),
    }


def _persist(result: Any, persist_dir: Path, prefix: str) -> None:
    persist_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = persist_dir / f"{prefix}_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2, default=str)
    log.info("[WF] persisted to %s", output_path)


def _sim_result_to_dict(sim: Any) -> dict[str, Any] | None:
    if sim is None:
        return None
    try:
        stats = getattr(sim, "stats", None)
        return {
            "window_index": getattr(sim, "window_index", None),
            "window_label": getattr(sim, "window_label", ""),
            "metric": getattr(sim, "metric", ""),
            "stats": {
                "n_samples": stats.n_samples if stats else 0,
                "mean": round(float(stats.mean), 6) if stats else 0.0,
                "std": round(float(stats.std), 6) if stats else 0.0,
                "median": round(float(stats.median), 6) if stats else 0.0,
                "prob_positive": round(float(stats.prob_positive), 4) if stats else 0.0,
            },
            "top_matches": [
                {
                    "start_date": match.start_date,
                    "end_date": match.end_date,
                    "similarity": round(float(match.similarity), 6),
                    "forward_cumulative": round(float(match.forward_cumulative), 6),
                }
                for match in getattr(sim, "top_matches", [])
            ],
        }
    except Exception:
        return None


def _sim_analysis_to_dict(sim: Any) -> dict[str, Any] | None:
    if sim is None:
        return None
    try:
        stats = getattr(sim, "aggregate_stats", None)
        aggregate = {}
        if stats is not None:
            aggregate = {
                "n_samples": stats.n_samples,
                "mean": round(float(stats.mean), 6),
                "std": round(float(stats.std), 6),
                "median": round(float(stats.median), 6),
                "prob_positive": round(float(stats.prob_positive), 4),
            }
        return {
            "config": getattr(sim, "config", {}),
            "aggregate_stats": aggregate,
            "most_common_match_dates": getattr(sim, "most_common_match_dates", []),
            "n_windows": len(getattr(sim, "results", [])),
        }
    except Exception:
        return None
