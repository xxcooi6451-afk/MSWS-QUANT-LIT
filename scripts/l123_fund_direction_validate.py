"""L1/L2 资金方向三日门禁。

校验：
  - main_in - main_out ≈ main_force_inflow（有覆盖时）
  - L1/L2 JSON 含 flow_direction / direction_schema_version
  - PIT / 降级标记合法
  - zt_reason 同名挂接覆盖不显著变差（相对可匹配基线）

退出码：0 通过 / 2 未过仍落盘 / 1 参数或 IO 错误
种子默认 20261212（与 l123_theme_template_compare 一致）。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.stockdb_fund_flow import (  # noqa: E402
    DIRECTION_SCHEMA_VERSION,
    write_json_atomic,
)
from quant.analysis.theme_fund_direction import (  # noqa: E402
    enrich_zt_reason_labels,
    extract_zt_reason_labels,
    identity_main_in_out_ok,
    load_concept_fund_index,
)

LB = _REPO / "outputs" / "lianban"
DEFAULT_FUND_DIR = _REPO / "outputs" / "theme_fund" / "full"
DEFAULT_OUT = _REPO / "outputs" / "theme_fund" / "l123_direction_validate"
SEED = 20261212


def _d8(value: str) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    return digits[:8]


def _candidate_dates(fund_dir: Path, start: str, end: str) -> list[str]:
    days: list[str] = []
    for path in fund_dir.glob("stockdb_tdx_concept_????????.json"):
        m = re.search(r"(\d{8})", path.name)
        if not m:
            continue
        d = m.group(1)
        if start <= d <= end:
            days.append(d)
    return sorted(set(days))


def _load_zt_reason(d8: str) -> list[dict[str, Any]]:
    path = LB / f"zt_reason_{d8}.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _check_layer_file(
    path: Path,
    *,
    expect_layer: str,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "ok": False,
        "reasons": [],
    }
    if not path.is_file():
        report["reasons"].append("file_missing")
        return report
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report["reasons"].append(f"json_error:{exc}")
        return report
    if not isinstance(payload, dict):
        report["reasons"].append("not_object")
        return report
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    items = [it for it in (payload.get("items") or []) if isinstance(it, dict)]
    report["item_count"] = len(items)
    report["layer"] = payload.get("layer") or meta.get("layer")
    report["membership_mode"] = meta.get("membership_mode")
    report["membership_degraded_from"] = meta.get("membership_degraded_from")
    report["direction_schema_version"] = meta.get("direction_schema_version")
    report["multi_membership_overlap"] = meta.get("multi_membership_overlap")
    report["ranking_integration"] = payload.get("ranking_integration")

    if report["layer"] not in {expect_layer, f"{expect_layer}_narrow"}:
        # L2_narrow 单独文件
        if expect_layer == "L2" and report["layer"] == "L2":
            pass
        elif expect_layer == "L2_narrow" and report["layer"] == "L2_narrow":
            pass
        else:
            report["reasons"].append(f"layer_mismatch:{report['layer']}")
    if meta.get("direction_schema_version") != DIRECTION_SCHEMA_VERSION:
        report["reasons"].append("direction_schema_version_mismatch")
    if meta.get("multi_membership_overlap") is not True:
        report["reasons"].append("multi_membership_overlap_not_true")
    if payload.get("ranking_integration") != "disabled":
        report["reasons"].append("ranking_integration_not_disabled")
    mode = meta.get("membership_mode")
    if mode not in {"point_in_time", "current"}:
        report["reasons"].append(f"bad_membership_mode:{mode}")
    if meta.get("membership_degraded_from") and mode != "current":
        report["reasons"].append("degraded_flag_without_current_mode")

    covered = [it for it in items if int(it.get("covered_members") or 0) > 0]
    with_dir = [
        it for it in covered
        if it.get("flow_direction") in {"inflow", "outflow", "balanced", "unknown"}
    ]
    identity_checked = 0
    identity_fail = 0
    for it in covered:
        ok = identity_main_in_out_ok(it)
        if ok is None:
            continue
        identity_checked += 1
        if not ok:
            identity_fail += 1
    report["covered_concepts"] = len(covered)
    report["direction_field_present"] = len(with_dir)
    report["identity_checked"] = identity_checked
    report["identity_fail"] = identity_fail
    if covered and len(with_dir) < len(covered):
        report["reasons"].append("flow_direction_missing_on_covered")
    if identity_checked and identity_fail / identity_checked > 0.01:
        report["reasons"].append("in_out_identity_fail_rate_gt_1pct")
    elif identity_checked == 0 and covered:
        # 旧文件可能尚无 in/out；记为缺字段而非硬失败，由调用方决定是否要求 regenerate
        report["reasons"].append("in_out_fields_missing")

    report["ok"] = not report["reasons"]
    return report


def _validate_day(d8: str, fund_dir: Path) -> dict[str, Any]:
    l2 = _check_layer_file(fund_dir / f"stockdb_tdx_concept_{d8}.json", expect_layer="L2")
    l1 = _check_layer_file(fund_dir / f"stockdb_tdx_industry_{d8}.json", expect_layer="L1")
    narrow_path = fund_dir / f"stockdb_tdx_concept_narrow_{d8}.json"
    narrow = (
        _check_layer_file(narrow_path, expect_layer="L2_narrow")
        if narrow_path.is_file()
        else {"exists": False, "ok": True, "reasons": ["narrow_optional_missing"], "skipped": True}
    )

    reasons = _load_zt_reason(d8)
    labels = extract_zt_reason_labels(reasons)
    enriched, enrich_meta = enrich_zt_reason_labels(
        labels, trade_date=d8, fund_dir=fund_dir, prefer_narrow=True
    )
    hit_rate = enrich_meta.get("fund_hit_rate")
    # 基线：L2 索引非空时，挂接率不应为 0（有 zt_reason 标签时）
    enrich_ok = True
    enrich_reasons: list[str] = []
    if labels and enrich_meta.get("available") and (hit_rate is None or hit_rate < 0.05):
        enrich_ok = False
        enrich_reasons.append("zt_reason_fund_hit_rate_lt_5pct")
    if not enrich_meta.get("available"):
        enrich_reasons.append("concept_fund_unavailable")
        enrich_ok = False

    day_ok = bool(l2.get("ok") and l1.get("ok") and enrich_ok)
    # narrow 缺文件不单独否决，但若存在则需通过
    if narrow_path.is_file() and not narrow.get("ok"):
        day_ok = False

    return {
        "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
        "d8": d8,
        "ok": day_ok,
        "l1": l1,
        "l2": l2,
        "l2_narrow": narrow,
        "zt_reason_labels": len(labels),
        "enrich": {
            "ok": enrich_ok,
            "reasons": enrich_reasons,
            "meta": enrich_meta,
            "hit_n": enrich_meta.get("fund_hit_n"),
            "hit_rate": hit_rate,
            "sample": [
                {
                    "label": row.get("label"),
                    "fund_hit": row.get("fund_hit"),
                    "flow_direction": (row.get("fund_direction") or {}).get("flow_direction"),
                }
                for row in enriched[:8]
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fund-dir", type=Path, default=DEFAULT_FUND_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--start", default="20260901")
    parser.add_argument("--end", default="20261212")
    parser.add_argument("--n", type=int, default=3, help="随机抽日数")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dates", nargs="*", help="显式日期列表，覆盖随机抽样")
    args = parser.parse_args(argv)

    fund_dir = args.fund_dir
    if args.dates:
        dates = [_d8(d) for d in args.dates]
    else:
        pool = _candidate_dates(fund_dir, _d8(args.start), _d8(args.end))
        if not pool:
            print(json.dumps({
                "ok": False,
                "error": "no_concept_files_in_range",
                "fund_dir": str(fund_dir),
            }, ensure_ascii=False))
            return 1
        rng = random.Random(int(args.seed))
        n = min(int(args.n), len(pool))
        dates = sorted(rng.sample(pool, n))

    days = [_validate_day(d, fund_dir) for d in dates]
    passed = sum(1 for d in days if d.get("ok"))
    summary = {
        "ok": passed == len(days) and len(days) > 0,
        "passed": passed,
        "total": len(days),
        "seed": int(args.seed),
        "dates": dates,
        "fund_dir": str(fund_dir),
        "direction_schema_version": DIRECTION_SCHEMA_VERSION,
        "ranking_integration": "disabled",
        "days": days,
    }
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = "_".join(dates) if len(dates) <= 3 else f"{dates[0]}_{dates[-1]}_n{len(dates)}"
    path = write_json_atomic(out_dir / f"l123_fund_direction_validate_{stamp}.json", summary)
    print(json.dumps({
        "ok": summary["ok"],
        "passed": passed,
        "total": len(days),
        "dates": dates,
        "output": str(path),
        "ranking_integration": "disabled",
    }, ensure_ascii=False))
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
