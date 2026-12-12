"""主力行为研究一周一检。

优先读取已有全年事件库；缺则当场重跑（可 --skip-run 强制只读）。

用法::

    python -m scripts.research_main_force_weekly_check
    python -m scripts.research_main_force_weekly_check --tag 2026

产物：reports/main_force_weekly/{YYYY-Www}.md + .json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    from quant.research.main_force_events import (
        DEFAULT_CODES,
        INTENT_FLAG,
        RULE_VERSION,
        VERSION,
        build_weekly_report,
        iso_week_tag,
        load_symbol_day_fund,
        render_weekly_markdown,
        walk_symbol_events,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--codes", default=",".join(DEFAULT_CODES))
    ap.add_argument("--days", type=int, default=252)
    ap.add_argument("--tag", default=None, help="事件库标签，默认当前年")
    ap.add_argument(
        "--events-dir",
        default=str(_REPO / "reports" / "main_force_events"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(_REPO / "reports" / "main_force_weekly"),
    )
    ap.add_argument("--stockdb-home", default=None)
    ap.add_argument(
        "--skip-run",
        action="store_true",
        help="不重跑，仅读已有事件库；缺文件则 incomplete",
    )
    args = ap.parse_args(argv)

    from datetime import date

    def _norm_code(raw: str) -> str:
        digits = "".join(ch for ch in raw if ch.isdigit())
        return digits.zfill(6)[-6:] if digits else raw.strip()

    codes = [_norm_code(c) for c in str(args.codes).split(",") if c.strip()]
    tag = args.tag or str(date.today().year)
    events_dir = Path(args.events_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    week = iso_week_tag()

    symbol_results: list[dict] = []
    for code in codes:
        code6 = "".join(ch for ch in code if ch.isdigit())[-6:]
        ev_path = events_dir / f"{code6}_{tag}.jsonl"
        snap_path = events_dir / f"{code6}_{tag}_snapshots.jsonl"
        if ev_path.is_file() and snap_path.is_file():
            events = _load_jsonl(ev_path)
            snaps = _load_jsonl(snap_path)
            label_counts: dict[str, int] = {}
            for s in snaps:
                lab = str(((s.get("tracks") or {}).get("track_full")) or "观望")
                label_counts[lab] = label_counts.get(lab, 0) + 1
            fund_ok = sum(
                1 for s in snaps if s.get("mrs_proxy") is not None
            )
            chip_ok = sum(
                1 for s in snaps if s.get("chip_phase")
            )
            n = len(snaps)
            symbol_results.append({
                "ok": n > 0,
                "code": code6,
                "coverage": {
                    "n_eval_days": n,
                    "fund_align_rate": round(fund_ok / n, 4) if n else 0.0,
                    "chip_model_ok_rate": round(chip_ok / n, 4) if n else 0.0,
                    "label_counts": label_counts,
                    "first_asof": snaps[0].get("asof") if snaps else None,
                    "last_asof": snaps[-1].get("asof") if snaps else None,
                },
                "events": events,
                "snapshots": snaps,
                "version": VERSION,
                "rule_version": RULE_VERSION,
            })
            print(f"[weekly] reuse {ev_path.name} events={len(events)}", flush=True)
            continue

        if args.skip_run:
            symbol_results.append({
                "ok": False,
                "code": code6,
                "coverage": {},
                "events": [],
                "error": "missing_event_store",
            })
            print(f"[weekly] missing {ev_path.name}", flush=True)
            continue

        print(f"[weekly] run events for {code6}…", flush=True)
        day_bars, funds, ready = load_symbol_day_fund(
            code6, stockdb_home=args.stockdb_home,
        )
        if not day_bars:
            symbol_results.append({
                "ok": False,
                "code": code6,
                "coverage": {},
                "events": [],
                "error": ready.get("hint") or "no_bars",
            })
            continue
        res = walk_symbol_events(
            code6, day_bars, funds, lookback_trading_days=int(args.days),
        )
        symbol_results.append(res)

    prev = None
    # 找上一份周报 JSON
    prev_candidates = sorted(out_dir.glob("*.json"), reverse=True)
    for p in prev_candidates:
        if p.stem == week:
            continue
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
            break
        except Exception:
            continue

    report = build_weekly_report(symbol_results, week_tag=week, prev_report=prev)
    report["intent_flag"] = INTENT_FLAG

    # 阈值变更登记（人工源）；有 numeric 变更则周报标注意
    changelog_path = _REPO / "docs" / "research" / "主力行为_阈值变更登记.json"
    if changelog_path.is_file():
        try:
            clog = json.loads(changelog_path.read_text(encoding="utf-8"))
            entries = list(clog.get("entries") or [])
            report["threshold_changelog_latest"] = entries[-3:] if entries else []
            if any(e.get("threshold_numeric_change") for e in entries[-1:]):
                report.setdefault("incomplete_reasons", [])
                # 不强制 incomplete：仅提示，由人工核对
                report["threshold_numeric_change_alert"] = True
        except Exception as exc:
            report["threshold_changelog_error"] = str(exc)

    md = render_weekly_markdown(report)
    json_path = out_dir / f"{week}.json"
    md_path = out_dir / f"{week}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    md_path.write_text(md, encoding="utf-8")
    print(f"[weekly] → {md_path}", flush=True)
    print(f"[weekly] status={report.get('status')}", flush=True)
    return 0 if report.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
