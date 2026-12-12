"""生产东财概念资金 vs StockDB×TDX 概念资金（含方向）对比。"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.stockdb_fund_flow import (  # noqa: E402
    _optional_finite,
    compare_with_em,
    load_em_concept_snapshot,
    summarize_reconcile_reports,
    write_json_atomic,
)
from quant.analysis.theme_alias import normalize_theme_label  # noqa: E402
from quant.analysis.theme_fund_direction import (  # noqa: E402
    enrich_zt_reason_labels,
    extract_zt_reason_labels,
)

FUND = _REPO / "outputs" / "theme_fund" / "full"
EM = _REPO / "home" / "data" / "sectors"
LB = _REPO / "outputs" / "lianban"
OUT = _REPO / "outputs" / "theme_fund" / "prod_compare"


def _stat(days: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    vals = [d[key] for d in days if d.get(key) is not None]
    if not vals:
        return None
    return {
        "min": round(min(vals), 6),
        "mean": round(mean(vals), 6),
        "max": round(max(vals), 6),
        "n": len(vals),
    }


def _direction_metrics(
    items: list[dict[str, Any]], em_rows: list[dict[str, Any]]
) -> tuple[int, float | None, list[dict[str, Any]]]:
    em_by: dict[str, dict[str, Any]] = {}
    for row in em_rows:
        norm = normalize_theme_label(str(row.get("name") or ""))
        if norm:
            em_by[norm] = row
    dir_agree: list[int] = []
    dir_known = 0
    disagree: list[dict[str, Any]] = []
    for it in items:
        name = str(it.get("name") or "").strip()
        norm = normalize_theme_label(name)
        em = em_by.get(norm)
        if em is None or int(it.get("covered_members") or 0) <= 0:
            continue
        if float(it.get("coverage_rate") or 0) < 0.8:
            continue
        sdb_net = _optional_finite(it.get("net_inflow"))
        em_net = _optional_finite(em.get("net_inflow"))
        if sdb_net is None or em_net is None:
            continue
        fd = it.get("flow_direction")
        if fd not in {"inflow", "outflow", "balanced"}:
            continue
        dir_known += 1
        if abs(em_net) < 1e-6:
            em_dir = "balanced"
        elif em_net > 0:
            em_dir = "inflow"
        else:
            em_dir = "outflow"
        if fd == "balanced":
            dir_ok = em_dir == "balanced" or abs(em_net) < abs(sdb_net) * 0.1 + 1
        else:
            dir_ok = fd == em_dir
        dir_agree.append(1 if dir_ok else 0)
        if not dir_ok:
            disagree.append({
                "name": name,
                "flow_direction": fd,
                "em_dir": em_dir,
                "sdb_net": sdb_net,
                "em_net": em_net,
                "flow_bias": it.get("flow_bias"),
            })
    disagree.sort(key=lambda x: abs(float(x["sdb_net"])), reverse=True)
    rate = round(sum(dir_agree) / len(dir_agree), 6) if dir_agree else None
    return dir_known, rate, disagree[:5]


def _prod_theme_day(d8: str) -> dict[str, Any]:
    reason_path = LB / f"zt_reason_{d8}.csv"
    labels: list[str] = []
    if reason_path.is_file():
        with reason_path.open(encoding="utf-8-sig", newline="") as f:
            labels = extract_zt_reason_labels(list(csv.DictReader(f)))
    enriched, meta = enrich_zt_reason_labels(
        labels, trade_date=d8, prefer_narrow=True
    )
    em_path = EM / f"concept_{d8}.json"
    em_rows = load_em_concept_snapshot(em_path, d8) if em_path.is_file() else []
    em_by = {
        normalize_theme_label(str(r.get("name") or "")): r
        for r in em_rows
        if str(r.get("name") or "").strip()
    }
    em_hit = 0
    both = 0
    sign_both: list[int] = []
    for row in enriched:
        lab = str(row.get("label") or "")
        em = em_by.get(lab) or em_by.get(normalize_theme_label(lab))
        eh = em is not None and _optional_finite(em.get("net_inflow")) is not None
        if eh:
            em_hit += 1
        sh = bool(row.get("fund_hit"))
        if eh and sh:
            both += 1
            sdb_net = _optional_finite(
                (row.get("fund_direction") or {}).get("net_inflow")
            )
            em_net = _optional_finite(em.get("net_inflow"))
            if (
                sdb_net is not None
                and em_net is not None
                and sdb_net != 0
                and em_net != 0
            ):
                sign_both.append(1 if (sdb_net > 0) == (em_net > 0) else 0)
    return {
        "d8": d8,
        "zt_labels": len(labels),
        "stockdb_hit_rate": meta.get("fund_hit_rate"),
        "em_hit_rate": round(em_hit / len(labels), 6) if labels else None,
        "both_hit_n": both,
        "both_sign_agree": (
            round(sum(sign_both) / len(sign_both), 6) if sign_both else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fund-dir", type=Path, default=FUND)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--tail-prod", type=int, default=5)
    args = parser.parse_args(argv)

    fund_dir = args.fund_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for path in sorted(fund_dir.glob("stockdb_em_reconcile_????????.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    summary = summarize_reconcile_reports(reports) if reports else {}
    if summary:
        write_json_atomic(out_dir / "stockdb_em_reconcile_summary_refreshed.json", summary)

    days: list[dict[str, Any]] = []
    for path in sorted(fund_dir.glob("stockdb_tdx_concept_????????.json")):
        m = re.search(r"(\d{8})", path.name)
        if not m:
            continue
        d8 = m.group(1)
        em_path = EM / f"concept_{d8}.json"
        if not em_path.is_file():
            continue
        sdb = json.loads(path.read_text(encoding="utf-8"))
        em_rows = load_em_concept_snapshot(em_path, d8)
        report = compare_with_em(sdb.get("items") or [], em_rows, d8)
        dir_known, dir_rate, disagree = _direction_metrics(
            list(sdb.get("items") or []), em_rows
        )
        metrics = report["metrics"]
        days.append({
            "d8": d8,
            "trade_date": report["trade_date"],
            "gate_passed": metrics.get("gate_passed"),
            "eligible_count": metrics.get("eligible_count"),
            "sign_agree_rate": metrics.get("sign_agree_rate"),
            "pearson": metrics.get("pearson"),
            "tdx_name_match_rate": metrics.get("tdx_name_match_rate"),
            "median_magnitude_ratio": metrics.get("median_magnitude_ratio"),
            "mean_coverage_rate": metrics.get("mean_coverage_rate"),
            "direction_known": dir_known,
            "direction_agree_rate": dir_rate,
            "membership_mode": (sdb.get("meta") or {}).get("membership_mode"),
            "top_disagree": disagree,
            "gate_reasons": report.get("gate_reasons") or [],
        })

    passed = sum(1 for d in days if d.get("gate_passed"))
    prod_days = [_prod_theme_day(d["d8"]) for d in days[-max(1, int(args.tail_prod)):]]

    result = {
        "ok": True,
        "comparison": "production_EM_concept_vs_stockdb_tdx_concept_direction",
        "ranking_integration": "disabled",
        "production_note": "雷达生产仍读东财 concept_*；StockDB 为并行研究层",
        "window": {
            "start": days[0]["trade_date"] if days else None,
            "end": days[-1]["trade_date"] if days else None,
            "days": len(days),
        },
        "gate_passed_days": passed,
        "gate_pass_rate": round(passed / len(days), 6) if days else None,
        "metrics": {
            "eligible_count": _stat(days, "eligible_count"),
            "sign_agree_rate": _stat(days, "sign_agree_rate"),
            "direction_agree_rate": _stat(days, "direction_agree_rate"),
            "pearson": _stat(days, "pearson"),
            "tdx_name_match_rate": _stat(days, "tdx_name_match_rate"),
            "median_magnitude_ratio": _stat(days, "median_magnitude_ratio"),
            "mean_coverage_rate": _stat(days, "mean_coverage_rate"),
        },
        "production_theme_attach_tail": prod_days,
        "days": days,
        "reconcile_summary_refreshed": {
            "window": summary.get("window"),
            "gate_passed_days": summary.get("gate_passed_days"),
            "days": summary.get("days"),
            "production_integration_allowed": summary.get(
                "production_integration_allowed"
            ),
        },
    }
    out_path = write_json_atomic(
        out_dir / "prod_vs_stockdb_direction_compare.json", result
    )
    print(json.dumps({
        "ok": True,
        "output": str(out_path),
        "window": result["window"],
        "gate_passed_days": f"{passed}/{len(days)}",
        "metrics": result["metrics"],
        "prod_tail": prod_days,
        "latest3": [
            {
                k: d[k]
                for k in (
                    "d8",
                    "gate_passed",
                    "eligible_count",
                    "sign_agree_rate",
                    "direction_agree_rate",
                    "pearson",
                    "tdx_name_match_rate",
                    "membership_mode",
                )
            }
            for d in days[-3:]
        ],
        "ranking_integration": "disabled",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
