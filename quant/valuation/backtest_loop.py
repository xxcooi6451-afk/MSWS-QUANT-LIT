"""C16 严格回测闭环：样本展开 → 准入分类 → 误差评分 → 分组可复现报告。

不自动拉行情重跑估值；输入为观测记录（预测 vs 事后实际）或带 run 摘要的作业。
STRICT 集强制 PIT_OK / 非 EXCLUDED；正式误差仅计 STRICT。
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .backtest_metrics import (
    evaluate_observations,
    render_error_report,
    write_error_report,
)
from .backtest_universe import (
    classify_run_for_backtest,
    expand_jobs,
    load_backtest_universe,
)
from .forecast_errors import evaluate_forecast_errors

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = _ROOT / "home" / "outputs" / "valuation_backtests"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _apply_run_estimates(base: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    if base.get("forecast_profit") is None:
        fc = run.get("forecast") or {}
        sc = (fc.get("scenarios") or {}).get("base") or {}
        base["forecast_profit"] = (
            sc.get("profit")
            or (sc.get("np") or {}).get("value")
            or fc.get("base_profit")
        )
    pe = (run.get("valuations") or {}).get("PE") or {}
    scenarios = pe.get("scenarios") or {}
    if base.get("equity_base") is None and scenarios:
        base.setdefault(
            "equity_bear", (scenarios.get("bear") or {}).get("equity_value")
        )
        base.setdefault(
            "equity_base", (scenarios.get("base") or {}).get("equity_value")
        )
        base.setdefault(
            "equity_bull", (scenarios.get("bull") or {}).get("equity_value")
        )
    return base


def _apply_run_observation(
    base: dict[str, Any], raw: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    cls = classify_run_for_backtest(run)
    base.setdefault("symbol", run.get("symbol"))
    base.setdefault("asof", run.get("data_cutoff_date") or run.get("valuation_date"))
    base.setdefault(
        "bucket",
        ((run.get("company_type") or {}).get("primary")) or raw.get("bucket"),
    )
    base["tier"] = cls.get("tier") or "EXCLUDED"
    base["classify"] = cls
    base.setdefault("pit_status", (run.get("inputs") or {}).get("pit_status"))
    base.setdefault("backtest_eligibility", run.get("backtest_eligibility"))
    return _apply_run_estimates(base, run)


def _infer_observation_tier(base: dict[str, Any]) -> dict[str, Any]:
    pit = str(base.get("pit_status") or "")
    elig = str(base.get("backtest_eligibility") or base.get("tier") or "")
    if base.get("tier"):
        return base
    if elig.startswith("EXCLUDED") or (pit and pit != "PIT_OK"):
        base["tier"] = "EXCLUDED"
    elif elig == "LOOSE":
        base["tier"] = "LOOSE"
    else:
        base["tier"] = "STRICT"
    return base


def normalize_observation(raw: dict[str, Any]) -> dict[str, Any]:
    """统一观测字段，便于 STRICT 过滤与评分。"""
    run = raw.get("run") if isinstance(raw.get("run"), dict) else None
    base = dict(raw)
    if run:
        base = _apply_run_observation(base, raw, run)
    else:
        base = _infer_observation_tier(base)
    # 兼容 forecast_errors 字段名
    if base.get("forecast_profit") is None:
        base["forecast_profit"] = base.get("predicted") or base.get("forecast_np")
    if base.get("actual_profit") is None:
        base["actual_profit"] = base.get("actual") or base.get("realized_np")
    return base


def attach_universe_meta(obs: dict[str, Any], universe: dict[str, Any] | None = None) -> dict[str, Any]:
    """用样本清单补 name/bucket。"""
    uni = universe or load_backtest_universe()
    by_sym = {
        str(r.get("symbol")): r for r in (uni.get("universe") or []) if r.get("symbol")
    }
    out = dict(obs)
    meta = by_sym.get(str(out.get("symbol") or ""))
    if meta:
        out.setdefault("name", meta.get("name"))
        out.setdefault("bucket", meta.get("bucket"))
        out.setdefault("intended_models", list(meta.get("intended_models") or []))
    return out


def build_job_coverage(
    observations: list[dict[str, Any]],
    *,
    tier: str = "STRICT",
) -> dict[str, Any]:
    """对照 universe 任务骨架，统计覆盖与缺口。"""
    jobs = expand_jobs(tier=tier)
    seen = {
        (str(o.get("symbol")), str(o.get("asof") or o.get("valuation_date") or "")[:10])
        for o in observations
    }
    covered = []
    missing = []
    for j in jobs:
        key = (str(j["symbol"]), str(j["asof"])[:10])
        if key in seen:
            covered.append(key)
        else:
            missing.append(
                {
                    "symbol": j["symbol"],
                    "asof": j["asof"],
                    "bucket": j.get("bucket"),
                }
            )
    return {
        "jobs_n": len(jobs),
        "covered_n": len(covered),
        "missing_n": len(missing),
        "coverage_rate": (len(covered) / len(jobs)) if jobs else None,
        "missing_sample": missing[:20],
    }


def _forecast_error_records(
    normalized: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "symbol": observation.get("symbol"),
            "asof": observation.get("asof"),
            "bucket": observation.get("bucket"),
            "horizon": observation.get("horizon") or "Y1",
            "predicted": observation.get("forecast_profit"),
            "actual": observation.get("actual_profit"),
            "pit_status": observation.get("pit_status")
            or (
                "PIT_OK"
                if str(observation.get("tier")).upper() == "STRICT"
                else "PIT_INCOMPLETE"
            ),
            "backtest_eligibility": (
                "STRICT"
                if str(observation.get("tier")).upper() == "STRICT"
                else str(
                    observation.get("backtest_eligibility")
                    or observation.get("tier")
                    or "EXCLUDED"
                )
            ),
        }
        for observation in normalized
    ]


def _loop_report_markdown(
    uni: dict[str, Any],
    coverage: dict[str, Any],
    metrics: dict[str, Any],
    fe: dict[str, Any],
) -> str:
    report_md = render_error_report(metrics)
    cov_rate = coverage.get("coverage_rate")
    cov_line = (
        f"- 覆盖率：`{cov_rate * 100:.1f}%`"
        if cov_rate is not None
        else "- 覆盖率：—"
    )
    return report_md + "\n".join(
        [
            "",
            "## 闭环覆盖（C16-1 × C16-3）",
            "",
            f"- universe 版本：`{uni.get('version')}`",
            f"- 任务数：`{coverage.get('jobs_n')}` · 已覆盖：`{coverage.get('covered_n')}`"
            f" · 缺口：`{coverage.get('missing_n')}`",
            cov_line,
            f"- forecast_errors 辅汇总 n=`{fe.get('used_n')}`"
            f" / 排除 `{fe.get('excluded_n')}`",
            "",
            "> 正式结论仅采用 STRICT；PIT_INCOMPLETE 不得进入误差主表。",
            "",
        ]
    )


def _write_loop_payload(
    payload: dict[str, Any],
    metrics: dict[str, Any],
    report_md: str,
    out_dir: str | Path | None,
    label: str,
) -> dict[str, Any]:
    root = Path(out_dir) if out_dir else _DEFAULT_OUT
    root.mkdir(parents=True, exist_ok=True)
    stem = f"bt_{_stamp()}_{(label or 'strict').replace(' ', '_')[:32]}"
    md_path = write_error_report(metrics, root / f"{stem}.md")
    md_path.write_text(report_md, encoding="utf-8")
    json_path = root / f"{stem}_loop.json"
    slim = {k: v for k, v in payload.items() if k != "report_markdown"}
    slim["report_path"] = str(md_path)
    json_path.write_text(
        json.dumps(slim, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    payload["report_path"] = str(md_path)
    payload["json_path"] = str(json_path)
    return payload


def run_strict_backtest_loop(
    observations: list[dict[str, Any]] | None = None,
    *,
    strict_only: bool = True,
    write: bool = False,
    out_dir: str | Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    """端到端闭环。

    observations 条目可为：
    - 显式 forecast_profit / actual_profit (+ optional equity band)
    - 或带 run 摘要 + actual_profit（事后实现）
    """
    uni = load_backtest_universe()
    raw_list = list(observations or [])
    normalized = [
        attach_universe_meta(normalize_observation(r), uni) for r in raw_list
    ]

    # 主评分：backtest_metrics（STRICT）
    metrics = evaluate_observations(normalized, strict_only=strict_only)

    # 辅：forecast_errors 同口径（便于对照）
    fe = evaluate_forecast_errors(
        _forecast_error_records(normalized),
        tier="STRICT" if strict_only else "LOOSE",
    )

    coverage = build_job_coverage(normalized, tier="STRICT")
    report_md = _loop_report_markdown(uni, coverage, metrics, fe)

    payload: dict[str, Any] = {
        "schema": "C16_strict_backtest_loop_v1",
        "created_at": _now(),
        "label": label or "strict_loop",
        "universe_version": uni.get("version"),
        "universe_path": uni.get("_path"),
        "strict_only": strict_only,
        "input_n": len(raw_list),
        "coverage": coverage,
        "metrics": metrics,
        "forecast_errors": {
            "used_n": fe.get("used_n"),
            "excluded_n": fe.get("excluded_n"),
            "summary": fe.get("summary"),
        },
        "report_markdown": report_md,
        "note": "闭环不自动重跑估值；actual_* 须事后填入。STRICT 才计正式误差。",
    }

    if write:
        payload = _write_loop_payload(payload, metrics, report_md, out_dir, label)

    return payload
