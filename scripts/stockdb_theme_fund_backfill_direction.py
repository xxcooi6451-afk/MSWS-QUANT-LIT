"""回补 StockDB 概念级资金方向（L1 HY + L2 GN）。

优先复用已有 stockdb_moneyflow_raw_*.json，避免重复打 StockDB。
不覆盖已有合格 PIT 日（membership_mode=point_in_time 且已含 direction_schema_version）。
缺 raw 且 StockDB 可用时才 live 拉取。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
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

DEFAULT_OUT = _REPO / "outputs" / "theme_fund" / "full"


def _d8(value: str) -> str:
    return re.sub(r"\D", "", str(value or ""))[:8]


def _ymd(d8: str) -> str:
    return f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"


def _trade_days(start: str, end: str, fund_dir: Path) -> list[str]:
    """候选日：已有 raw / moneyflow / concept 任一，且落在区间内。"""
    s, e = _d8(start), _d8(end)
    days: set[str] = set()
    for pattern in (
        "stockdb_moneyflow_raw_????????.json",
        "stockdb_moneyflow_????????.json",
        "stockdb_tdx_concept_????????.json",
    ):
        for path in fund_dir.glob(pattern):
            m = re.search(r"(\d{8})", path.name)
            if m and s <= m.group(1) <= e:
                days.add(m.group(1))
    return sorted(days)


def _is_qualified_pit(concept_path: Path) -> bool:
    if not concept_path.is_file():
        return False
    try:
        payload = json.loads(concept_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    if meta.get("membership_mode") != "point_in_time":
        return False
    if meta.get("direction_schema_version") != DIRECTION_SCHEMA_VERSION:
        return False
    items = payload.get("items") or []
    if not items:
        return False
    # 至少一条有 in/out
    for it in items:
        if not isinstance(it, dict):
            continue
        if it.get("main_in") is not None and it.get("main_out") is not None:
            return True
    return False


def _run_day(
    d8: str,
    *,
    fund_dir: Path,
    concept_db: Path,
    stockdb_home: str,
    membership_mode: str,
    live: bool,
) -> dict[str, Any]:
    raw = fund_dir / f"stockdb_moneyflow_raw_{d8}.json"
    concept = fund_dir / f"stockdb_tdx_concept_{d8}.json"
    industry = fund_dir / f"stockdb_tdx_industry_{d8}.json"

    if _is_qualified_pit(concept) and industry.is_file():
        return {
            "d8": d8,
            "status": "skipped_qualified_pit",
            "concept": str(concept),
        }

    cmd = [
        sys.executable,
        str(_REPO / "scripts" / "stockdb_theme_fund.py"),
        "--date", d8,
        "--concept-db", str(concept_db),
        "--out-dir", str(fund_dir),
        "--membership-mode", membership_mode,
    ]
    if raw.is_file():
        cmd.extend(["--input", str(raw)])
    elif not live:
        return {"d8": d8, "status": "skipped_no_raw", "raw": str(raw)}
    else:
        if stockdb_home:
            cmd.extend(["--stockdb-home", stockdb_home])

    em = _REPO / "home" / "data" / "sectors" / f"concept_{d8}.json"
    if em.is_file():
        cmd.extend(["--em-file", str(em)])

    proc = subprocess.run(
        cmd,
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    summary: dict[str, Any] = {}
    try:
        summary = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except json.JSONDecodeError:
        summary = {"raw_stdout": (proc.stdout or "")[-500:]}
    return {
        "d8": d8,
        "status": "ok" if proc.returncode in (0, 2) else "failed",
        "exit_code": proc.returncode,
        "summary": summary,
        "stderr_tail": (proc.stderr or "")[-400:],
        "has_industry": industry.is_file(),
        "has_concept": concept.is_file(),
        "has_narrow": (fund_dir / f"stockdb_tdx_concept_narrow_{d8}.json").is_file(),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="20260901")
    parser.add_argument("--end", default="")
    parser.add_argument("--fund-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--concept-db",
        type=Path,
        default=_REPO / "data" / "tdx_concept.db",
    )
    parser.add_argument(
        "--stockdb-home",
        default=os.getenv("STOCKDB_HOME", r"D:\数据库\stockdb"),
    )
    parser.add_argument(
        "--membership-mode",
        choices=("point_in_time", "current"),
        default="point_in_time",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="缺 raw 时向 StockDB 拉取；默认只重放已有 raw",
    )
    parser.add_argument("--limit", type=int, default=0, help="最多处理 N 日（0=不限）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    end = args.end or __import__("datetime").date.today().strftime("%Y%m%d")
    days = _trade_days(args.start, end, args.fund_dir)
    if args.limit and args.limit > 0:
        days = days[: int(args.limit)]

    results: list[dict[str, Any]] = []
    for d8 in days:
        if args.dry_run:
            concept = args.fund_dir / f"stockdb_tdx_concept_{d8}.json"
            results.append({
                "d8": d8,
                "status": (
                    "would_skip_qualified_pit"
                    if _is_qualified_pit(concept)
                    else "would_run"
                ),
                "has_raw": (args.fund_dir / f"stockdb_moneyflow_raw_{d8}.json").is_file(),
            })
            continue
        results.append(
            _run_day(
                d8,
                fund_dir=args.fund_dir,
                concept_db=args.concept_db,
                stockdb_home=str(args.stockdb_home or ""),
                membership_mode=args.membership_mode,
                live=bool(args.live),
            )
        )

    counts: dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    report = {
        "ok": counts.get("failed", 0) == 0,
        "start": _d8(args.start),
        "end": _d8(end),
        "days": len(results),
        "counts": counts,
        "live": bool(args.live),
        "dry_run": bool(args.dry_run),
        "ranking_integration": "disabled",
        "direction_schema_version": DIRECTION_SCHEMA_VERSION,
        "results": results,
    }
    out_path = write_json_atomic(
        args.fund_dir / f"stockdb_direction_backfill_{_d8(args.start)}_{_d8(end)}.json",
        report,
    )
    print(json.dumps({
        "ok": report["ok"],
        "days": len(results),
        "counts": counts,
        "output": str(out_path),
        "ranking_integration": "disabled",
    }, ensure_ascii=False))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
