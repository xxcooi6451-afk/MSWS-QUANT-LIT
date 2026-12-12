"""历史时点回测样本（C16-1）与 PIT 隔离（C16-3）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT = _ROOT / "deploy" / "data" / "valuation" / "backtest_universe_v1.yaml"


@lru_cache(maxsize=4)
def load_backtest_universe(path: str | None = None) -> dict[str, Any]:
    fp = Path(path) if path else _DEFAULT
    if not fp.is_file():
        return {
            "version": "missing",
            "universe": [],
            "asof_dates": [],
            "error": f"not found: {fp}",
        }
    data = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
    data["_path"] = str(fp)
    return data


def list_symbols() -> list[str]:
    uni = load_backtest_universe().get("universe") or []
    return [str(x.get("symbol")) for x in uni if x.get("symbol")]


def expand_jobs(
    *,
    tier: str = "STRICT",
) -> list[dict[str, Any]]:
    """展开 symbol × asof 任务骨架（不执行估值）。"""
    data = load_backtest_universe()
    dates = list(data.get("asof_dates") or [])
    jobs: list[dict[str, Any]] = []
    for row in data.get("universe") or []:
        sym = row.get("symbol")
        if not sym:
            continue
        for d in dates:
            jobs.append(
                {
                    "symbol": sym,
                    "name": row.get("name"),
                    "bucket": row.get("bucket"),
                    "asof": d,
                    "valuation_date": d,
                    "data_cutoff_date": d,
                    "tier": tier,
                    "intended_models": list(row.get("intended_models") or []),
                }
            )
    return jobs


def classify_run_for_backtest(run: dict[str, Any]) -> dict[str, Any]:
    """按 C16-3 给单次 run 贴回测集标签。"""
    eligibility = run.get("backtest_eligibility")
    pit = str((run.get("inputs") or {}).get("pit_status") or "PIT_INCOMPLETE")
    schema = ((run.get("data_quality") or {}).get("schema") or {}).get("status")
    rules = (load_backtest_universe().get("eligibility_rules") or {}).get("STRICT") or {}
    need_pit = rules.get("require_pit_status", "PIT_OK")
    ban_schema = rules.get("require_schema_not", "FAIL")

    reasons: list[str] = []
    if eligibility == "EXCLUDED_PIT_INCOMPLETE" or pit != need_pit:
        reasons.append(f"PIT={pit}")
    if schema == ban_schema:
        reasons.append(f"schema={schema}")
    if reasons:
        return {
            "tier": "EXCLUDED",
            "reasons": reasons,
            "strict_ok": False,
            "loose_ok": True,
        }
    if eligibility == "LOOSE":
        return {
            "tier": "LOOSE",
            "reasons": ["eligibility=LOOSE"],
            "strict_ok": False,
            "loose_ok": True,
        }
    return {"tier": "STRICT", "reasons": [], "strict_ok": True, "loose_ok": True}
