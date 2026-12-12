"""长样本多周期验证对账汇总（离线样本 + 落盘账本）。

用于 P3 之后的研究验收：按 asof 样本聚合 pass_rate、horizon/target 覆盖与归因分布。
不替代单次 verification/run；不宣称实盘交易胜率。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEDGER = _ROOT / "home" / "data" / "theme" / "verification_samples.jsonl"
_RULE_VERSION = "sample-recon-2026.12"


def _ledger_path() -> Path:
    raw = os.environ.get("VIBE_THEME_VERIFY_SAMPLES", "").strip()
    return Path(raw) if raw else _DEFAULT_LEDGER


def _done_result_counts(
    results: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], int]:
    by_horizon: dict[str, dict[str, int]] = {}
    by_target: dict[str, dict[str, int]] = {}
    incomplete_n = 0
    for result in results:
        if not isinstance(result, dict):
            continue
        status = str(result.get("status") or "")
        if status != "DONE":
            incomplete_n += 1
            continue
        horizon = str(result.get("horizon") or "")
        target = str(result.get("target") or "UNKNOWN")
        for bag, key in ((by_horizon, horizon), (by_target, target)):
            cell = bag.setdefault(key, {"done": 0, "pass": 0})
            cell["done"] += 1
            if result.get("passed"):
                cell["pass"] += 1
    return by_horizon, by_target, incomplete_n


def compact_verification_sample(
    verification: dict[str, Any] | None,
    attribution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把单次多周期验证压成可落盘样本行。"""
    v = verification or {}
    by_horizon, by_target, incomplete_n = _done_result_counts(v.get("results") or [])
    codes = [
        str(a["code"])
        for a in (attribution or {}).get("attributions") or []
        if isinstance(a, dict) and a.get("code")
    ]
    return {
        "asof": v.get("asof") or "",
        "run_id": v.get("run_id") or "",
        "theme_id": v.get("theme_id") or "",
        "theme_name": v.get("theme_name") or "",
        "pass_rate": v.get("pass_rate"),
        "n_done": int(v.get("n_done") or 0),
        "n_passed": int(v.get("n_passed") or 0),
        "incomplete_n": incomplete_n,
        "horizons": list(v.get("horizons") or []),
        "by_horizon": by_horizon,
        "by_target": by_target,
        "attribution_codes": codes,
        "rule_version": v.get("rule_version") or _RULE_VERSION,
    }


def append_sample_ledger(
    sample: dict[str, Any],
    *,
    path: str | Path | None = None,
) -> Path:
    """追加一行 JSONL 样本（研究账本）。"""
    fp = Path(path) if path else _ledger_path()
    fp.parent.mkdir(parents=True, exist_ok=True)
    with fp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return fp


def load_sample_ledger(
    *,
    path: str | Path | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    fp = Path(path) if path else _ledger_path()
    if not fp.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = fp.read_text(encoding="utf-8").splitlines()
    except Exception:
        logger.exception("read sample ledger failed: %s", fp)
        return []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            rows.append(row)
        if len(rows) >= max(1, min(5000, int(limit))):
            break
    rows.reverse()
    return rows


def _merge_rate_bag(
    dst: dict[str, dict[str, int]], src: dict[str, Any] | None
) -> None:
    for k, cell in (src or {}).items():
        if not isinstance(cell, dict):
            continue
        slot = dst.setdefault(str(k), {"done": 0, "pass": 0})
        slot["done"] += int(cell.get("done") or 0)
        slot["pass"] += int(cell.get("pass") or 0)


def _rate(cell: dict[str, int]) -> float | None:
    done = int(cell.get("done") or 0)
    if done <= 0:
        return None
    return round(int(cell.get("pass") or 0) / done, 4)


def _normalize_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for row in rows:
        if "by_horizon" in row or "n_done" in row:
            normalized.append(row)
        elif isinstance(row.get("verification"), dict):
            normalized.append(
                compact_verification_sample(
                    row.get("verification"), row.get("attribution")
                )
            )
        elif isinstance(row.get("results"), list):
            normalized.append(compact_verification_sample(row))
    return normalized


def _aggregate_samples(
    normalized: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int], set[str], set[str], list[float], int, int, int, dict[str, int]]:
    by_horizon: dict[str, dict[str, int]] = {}
    by_target: dict[str, dict[str, int]] = {}
    attr_counts: dict[str, int] = {}
    asofs: set[str] = set()
    themes: set[str] = set()
    rates: list[float] = []
    total_done = 0
    total_pass = 0
    incomplete = 0
    horizon_cover = {str(h): 0 for h in (1, 3, 5, 10)}
    for sample in normalized:
        asof = str(sample.get("asof") or "")
        if asof:
            asofs.add(asof)
        theme = str(sample.get("theme_id") or sample.get("theme_name") or "")
        if theme:
            themes.add(theme)
        pass_rate = sample.get("pass_rate")
        if isinstance(pass_rate, (int, float)):
            rates.append(float(pass_rate))
        total_done += int(sample.get("n_done") or 0)
        total_pass += int(sample.get("n_passed") or 0)
        incomplete += int(sample.get("incomplete_n") or 0)
        _merge_rate_bag(by_horizon, sample.get("by_horizon"))
        _merge_rate_bag(by_target, sample.get("by_target"))
        for code in sample.get("attribution_codes") or []:
            attr_counts[str(code)] = attr_counts.get(str(code), 0) + 1
        for horizon in horizon_cover:
            cell = (sample.get("by_horizon") or {}).get(horizon)
            if isinstance(cell, dict) and int(cell.get("done") or 0) > 0:
                horizon_cover[horizon] += 1
    return by_horizon, by_target, attr_counts, asofs, themes, rates, total_done, total_pass, incomplete, horizon_cover


def build_long_sample_report(
    samples: list[dict[str, Any]] | None,
    *,
    min_samples: int = 5,
) -> dict[str, Any]:
    """聚合长样本对账报告。"""
    rows = [r for r in (samples or []) if isinstance(r, dict)]
    # 兼容直接传入 verification 包
    normalized = _normalize_samples(rows)

    by_horizon, by_target, attr_counts, asofs, themes, rates, total_done, total_pass, incomplete, horizon_cover = _aggregate_samples(normalized)

    n = len(normalized)
    coverage = {
        h: {
            "samples_with_done": horizon_cover[h],
            "coverage_pct": round(100.0 * horizon_cover[h] / n, 2) if n else 0.0,
        }
        for h in ("1", "3", "5", "10")
    }
    horizon_rates = {
        k: {"done": v["done"], "pass": v["pass"], "pass_rate": _rate(v)}
        for k, v in sorted(by_horizon.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else 0)
    }
    target_rates = {
        k: {"done": v["done"], "pass": v["pass"], "pass_rate": _rate(v)}
        for k, v in sorted(by_target.items())
    }
    mean_pr = round(sum(rates) / len(rates), 4) if rates else None
    overall = round(total_pass / total_done, 4) if total_done else None

    ready = n >= max(1, int(min_samples))
    return {
        "ok": True,
        "ready": ready,
        "min_samples": int(min_samples),
        "sample_n": n,
        "asof_n": len(asofs),
        "theme_n": len(themes),
        "overall_pass_rate": overall,
        "mean_sample_pass_rate": mean_pr,
        "total_done": total_done,
        "total_passed": total_pass,
        "incomplete_n": incomplete,
        "horizon_coverage": coverage,
        "by_horizon": horizon_rates,
        "by_target": target_rates,
        "attribution_counts": dict(
            sorted(attr_counts.items(), key=lambda x: (-x[1], x[0]))
        ),
        "note": (
            "长样本对账仅评价研究判断可复核性；不是交易胜率。"
            + ("" if ready else f" 样本不足 {min_samples}，报告仅供预览。")
        ),
        "rule_version": _RULE_VERSION,
    }


def build_report_from_ledger(
    *,
    path: str | Path | None = None,
    limit: int = 500,
    min_samples: int = 5,
) -> dict[str, Any]:
    samples = load_sample_ledger(path=path, limit=limit)
    report = build_long_sample_report(samples, min_samples=min_samples)
    report["ledger_path"] = str(Path(path) if path else _ledger_path())
    report["ledger_n"] = len(samples)
    return report
