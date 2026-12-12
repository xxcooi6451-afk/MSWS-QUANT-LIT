"""Run the read-only StockDB theme-fund shadow evaluation."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402
from quant.analysis.theme_fund_shadow import evaluate_shadow  # noqa: E402
from quant.store.trade_calendar import DEFAULT_CN_CALENDAR  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _d8(value: str) -> str:
    return str(value).replace("-", "")[:8]


def _stockdb_dates(fund_dir: Path) -> list[str]:
    dates = []
    for path in fund_dir.glob("stockdb_tdx_concept_*.json"):
        match = re.search(r"(\d{8})", path.name)
        if match:
            dates.append(match.group(1))
    return sorted(set(dates))


def _index(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("name") or "").strip(): item
        for item in items
        if str(item.get("name") or "").strip()
    }


def _membership_condition(membership_mode: str) -> str:
    return (
        "point_in_time_snapshot"
        if membership_mode == "point_in_time"
        else "conditional_current_membership"
    )


def _snapshot_id(payload: dict[str, Any]) -> str | None:
    snapshot = payload.get("membership_snapshot") or {}
    value = str(snapshot.get("snapshot_id") or "")
    return value or None


def _concept_membership_meta(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "path": str(path),
            "built_at": None,
            "point_in_time_intervals": False,
            "snapshot_count": 0,
        }
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(
            "SELECT value FROM meta WHERE key='built_at'"
        ).fetchone()
        try:
            snapshot_count = int(connection.execute(
                "SELECT COUNT(*) FROM concept_snapshot"
            ).fetchone()[0])
        except sqlite3.OperationalError:
            snapshot_count = 0
        return {
            "path": str(path),
            "built_at": row[0] if row else None,
            "point_in_time_intervals": snapshot_count > 0,
            "snapshot_count": snapshot_count,
        }
    finally:
        connection.close()


def build_dataset(
    *,
    fund_dir: Path,
    start: str,
    end: str,
    candidate_limit: int,
    membership_mode: str = "point_in_time",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Align same-day features with the expected next trading-day EM label."""
    if membership_mode not in ("point_in_time", "current"):
        raise ValueError("membership_mode must be 'point_in_time' or 'current'")
    em_history = tr._load_concept_fund_history()
    ladder_dates = set(tr.list_ladder_dates(limit=80))
    days = []
    audit = []

    for d8 in _stockdb_dates(fund_dir):
        if not (_d8(start) <= d8 <= _d8(end)):
            continue
        ymd = tr._ymd(d8)
        day_audit: dict[str, Any] = {
            "trade_date": ymd,
            "radar_themes": 0,
            "matched_items": 0,
        }
        if d8 not in ladder_dates:
            day_audit["skip_reason"] = "missing_same_day_ladder"
            audit.append(day_audit)
            continue
        expected_next_date = DEFAULT_CN_CALENDAR.next_trading_day(
            date.fromisoformat(ymd)
        ).isoformat()
        if expected_next_date not in em_history:
            day_audit["expected_next_date"] = expected_next_date
            day_audit["skip_reason"] = "missing_next_day_em_label"
            audit.append(day_audit)
            continue
        next_date = expected_next_date
        day_audit["next_date"] = next_date

        stockdb_path = fund_dir / f"stockdb_tdx_concept_{d8}.json"
        stockdb_payload = _read_json(stockdb_path)
        stockdb_meta = dict(stockdb_payload.get("meta") or {})
        stockdb_mode = str(stockdb_meta.get("membership_mode") or "current")
        stockdb_snapshot_id = _snapshot_id(stockdb_meta)
        day_audit["stockdb_membership_mode"] = stockdb_mode
        day_audit["stockdb_snapshot_id"] = stockdb_snapshot_id
        if stockdb_mode != membership_mode:
            day_audit["skip_reason"] = (
                "stockdb_membership_not_point_in_time"
                if membership_mode == "point_in_time"
                else "stockdb_membership_mode_mismatch"
            )
            audit.append(day_audit)
            continue
        if membership_mode == "point_in_time" and not stockdb_snapshot_id:
            day_audit["skip_reason"] = "missing_stockdb_membership_snapshot"
            audit.append(day_audit)
            continue
        stockdb = _index(stockdb_payload.get("items") or [])
        em_today = em_history.get(ymd) or {}
        em_next = em_history[next_date]
        radar = tr.get_theme_radar(
            top_n=candidate_limit,
            date=d8,
            membership_mode=membership_mode,
        )
        themes = radar.get("themes") or []
        day_audit["radar_themes"] = len(themes)
        if radar.get("fund_snapshot_date") != ymd:
            day_audit["skip_reason"] = "missing_same_day_radar_fund_snapshot"
            audit.append(day_audit)
            continue
        radar_mode = str(radar.get("membership_mode") or "current")
        radar_snapshot_id = _snapshot_id(radar)
        day_audit["radar_membership_mode"] = radar_mode
        day_audit["radar_snapshot_id"] = radar_snapshot_id
        if radar_mode != membership_mode:
            day_audit["skip_reason"] = "radar_membership_mode_mismatch"
            audit.append(day_audit)
            continue
        if membership_mode == "point_in_time" and (
            radar.get("membership_status") != "available" or not radar_snapshot_id
        ):
            day_audit["skip_reason"] = "missing_radar_membership_snapshot"
            audit.append(day_audit)
            continue
        if (
            membership_mode == "point_in_time"
            and radar_snapshot_id != stockdb_snapshot_id
        ):
            day_audit["skip_reason"] = "membership_snapshot_mismatch"
            audit.append(day_audit)
            continue
        day_audit["membership_snapshot_id"] = stockdb_snapshot_id

        items = []
        for theme in themes:
            name = str(theme.get("name") or "")
            stock = tr._match_fund_snap(name, stockdb)
            current = tr._match_fund_snap(name, em_today)
            future = tr._match_fund_snap(name, em_next)
            if not stock or not current or not future:
                continue
            if float(stock.get("coverage_rate") or 0) < 0.8:
                continue
            if current.get("pct") is None or future.get("pct") is None:
                continue
            items.append({
                "name": name,
                "base_score": float(theme.get("score") or 0),
                "stockdb_net_inflow": float(stock["net_inflow"]),
                "stockdb_large_force_inflow": float(
                    stock.get("large_force_inflow") or 0
                ),
                "stockdb_coverage_rate": float(stock["coverage_rate"]),
                "em_pct": float(current["pct"]),
                "member_count": int(stock.get("declared_member_count") or 0),
                "next_pct": float(future["pct"]),
            })
        day_audit["matched_items"] = len(items)
        if len(items) < 5:
            day_audit["skip_reason"] = "fewer_than_5_matched_themes"
            audit.append(day_audit)
            continue
        days.append({
            "trade_date": ymd,
            "next_date": next_date,
            "membership_mode": membership_mode,
            "membership_condition": _membership_condition(membership_mode),
            "membership_snapshot_id": stockdb_snapshot_id,
            "items": items,
        })
        audit.append(day_audit)

    return days, {
        "stockdb_snapshot_days": len(_stockdb_dates(fund_dir)),
        "paired_days": len(days),
        "candidate_limit": int(candidate_limit),
        "membership_mode": membership_mode,
        "membership_condition": _membership_condition(membership_mode),
        "daily_audit": audit,
    }


def _number(value: float | None) -> str:
    return "NA" if value is None else f"{value:.6f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    summary = report["evaluation"]["summary"]
    diagnostics = report["evaluation"]["diagnostics"]
    cost = diagnostics["cost"]
    significance = diagnostics["significance"]["top_return_delta_net"]
    stability = diagnostics["stability"]
    point_in_time = report["membership_mode"] == "point_in_time"
    membership_text = (
        "enforced; radar and StockDB snapshot IDs must match"
        if point_in_time
        else "not enforced; conditional current-membership research"
    )
    lines = [
        "# StockDB theme-fund shadow evaluation",
        "",
        f"- StockDB snapshots: {report['data_audit']['stockdb_snapshot_days']}",
        f"- Paired evaluation days: {summary['evaluated_days']}",
        f"- Research gate: `{report['evaluation']['gate']['pass']}` "
        f"({report['evaluation']['gate']['reason']})",
        "- Production integration: **disabled**",
        f"- Concept membership mode: `{report['membership_mode']}`",
        f"- Point-in-time concept membership: **{membership_text}**",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| {key} | {_number(summary[key])} |"
        for key in (
        "raw_fund_ic",
        "residual_ic",
        "fund_direction_hit_rate",
        "baseline_ic",
        "shadow_ic",
        "incremental_ic",
        "baseline_top_return",
        "shadow_top_return",
        "top_return_delta",
        "baseline_top_hit_rate",
        "shadow_top_hit_rate",
        "top_hit_delta",
        "baseline_top_turnover",
        "shadow_top_turnover",
        "top_turnover_delta",
        )
    )
    lines += [
        "",
        "## P1 diagnostics",
        "",
        f"- One-way cost assumption: **{cost['one_way_cost_bps']:g} bps**",
        f"- Net TopN return delta: {_number(cost['top_return_delta_net'])} "
        "percentage points",
        f"- Incremental cost drag: {_number(cost['incremental_cost_drag'])} "
        "percentage points",
        f"- Net increment significance: `{significance['status']}`; "
        f"p={_number(significance['p_value'])}; "
        f"95% CI=[{_number(significance['ci_lower'])}, "
        f"{_number(significance['ci_upper'])}]",
        f"- Cross-window stability: `{stability['status']}`; "
        f"stable={stability['stable']}; positive net windows="
        f"{stability['positive_net_return_windows']}/"
        f"{stability['window_count']}",
    ]
    if stability["windows"]:
        lines += [
            "",
            "| Start | End | Days | Incremental IC | Gross delta | Net delta |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(
            f"| {row['start_date']} | {row['end_date']} "
            f"| {row['sample_days']} | {_number(row['incremental_ic'])} "
            f"| {_number(row['top_return_delta'])} "
            f"| {_number(row['top_return_delta_net'])} |"
            for row in stability["windows"]
        )
    else:
        lines += [
            "",
            "No qualified time windows; significance and stability are "
            "indeterminate.",
        ]
    lines += [
        "",
        "## Daily audit",
        "",
        "| Date | Next date | Radar themes | Matched | TDX snapshot | Skip reason |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for row in report["data_audit"]["daily_audit"]:
        lines.append(
            f"| {row['trade_date']} | {row.get('next_date') or '-'} "
            f"| {row['radar_themes']} | {row['matched_items']} "
            f"| {row.get('membership_snapshot_id') or '-'} "
            f"| {row.get('skip_reason') or '-'} |"
        )
    interpretation = (
        "Only days with matching radar and StockDB point-in-time TDX snapshots "
        "are included. Dates without verifiable historical membership remain "
        "unknown and are skipped."
        if point_in_time
        else
        "Current TDX membership may contain look-ahead. This is conditional "
        "current-membership research, not a fully point-in-time backtest."
    )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        interpretation + " These metrics are not authorization to change "
        "production scores or signals.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fund-dir", type=Path, default=Path("outputs/theme_fund/full")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="默认按成分模式写入 shadow_pit 或 shadow_current，保留旧报告",
    )
    parser.add_argument("--start", default="20261023")
    parser.add_argument("--end", default="20261119")
    parser.add_argument("--candidate-limit", type=int, default=80)
    parser.add_argument(
        "--membership-mode",
        choices=("point_in_time", "current"),
        default="point_in_time",
    )
    parser.add_argument("--weight", type=float, default=2.0)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="单边换手成本（bps），用于影子扣费诊断，默认 10",
    )
    args = parser.parse_args()

    days, audit = build_dataset(
        fund_dir=args.fund_dir,
        start=args.start,
        end=args.end,
        candidate_limit=args.candidate_limit,
        membership_mode=args.membership_mode,
    )
    evaluation = evaluate_shadow(
        days,
        weight=args.weight,
        top_n=args.top_n,
        cost_bps=args.cost_bps,
    )
    out_dir = args.out_dir or Path(
        "outputs/theme_fund/shadow_pit"
        if args.membership_mode == "point_in_time"
        else "outputs/theme_fund/shadow_current"
    )
    membership_limit = (
        "Only matching radar and StockDB point-in-time snapshot IDs are admitted"
        if args.membership_mode == "point_in_time"
        else "Current TDX membership may contain look-ahead; research is conditional"
    )
    report = {
        "data_audit": audit,
        "concept_membership": _concept_membership_meta(Path(tr.CONCEPT_DB)),
        "evaluation": evaluation,
        "research_only": True,
        "membership_mode": args.membership_mode,
        "membership_condition": _membership_condition(args.membership_mode),
        "production_integration_allowed": False,
        "ranking_integration": "disabled",
        "limitations": [
            membership_limit,
            "Radar candidates are capped by the configured candidate limit",
            "At least 20 paired days are required for the research gate; "
            "net incremental return must pass a paired 95% significance check "
            "and all four chronological windows must have positive net return "
            "and incremental IC",
            "The one-way cost assumption is a research scenario, not measured "
            "execution slippage; production review still targets 60 paired days",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "stockdb_theme_shadow_dataset.json"
    report_path = out_dir / "stockdb_theme_shadow_report.json"
    markdown_path = out_dir / "stockdb_theme_shadow_report.md"
    dataset_path.write_text(
        json.dumps(days, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(report, markdown_path)
    print(json.dumps({
        "paired_days": evaluation["summary"]["evaluated_days"],
        "summary": evaluation["summary"],
        "diagnostics": evaluation["diagnostics"],
        "gate": evaluation["gate"],
        "membership_mode": args.membership_mode,
        "membership_condition": report["membership_condition"],
        "production_integration_allowed": False,
        "report": str(markdown_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
