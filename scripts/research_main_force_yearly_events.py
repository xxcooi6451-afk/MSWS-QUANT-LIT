"""主力行为全年事件研究入口（研究证据，≠交易建议）。

用法::

    python -m scripts.research_main_force_yearly_events
    python -m scripts.research_main_force_yearly_events --codes 600519,300750 --days 120

产物：
- reports/main_force_events/{code}_{tag}.jsonl  事件行
- reports/main_force_events/summary_{tag}.json  多票汇总
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main(argv: list[str] | None = None) -> int:
    from quant.research.main_force_events import (
        DEFAULT_CODES,
        INTENT_FLAG,
        RULE_VERSION,
        VERSION,
        load_symbol_day_fund,
        walk_symbol_events,
        write_jsonl,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--codes",
        default=",".join(DEFAULT_CODES),
        help="逗号分隔代码，默认 6 票样本池",
    )
    ap.add_argument("--days", type=int, default=252, help="评估交易日窗口")
    ap.add_argument(
        "--out-dir",
        default=str(_REPO / "reports" / "main_force_events"),
        help="事件库输出目录",
    )
    ap.add_argument("--stockdb-home", default=None)
    ap.add_argument("--tag", default=None, help="文件名标签，默认用年份")
    args = ap.parse_args(argv)

    def _norm_code(raw: str) -> str:
        digits = "".join(ch for ch in raw if ch.isdigit())
        return digits.zfill(6)[-6:] if digits else raw.strip()

    codes = [_norm_code(c) for c in str(args.codes).split(",") if c.strip()]
    tag = args.tag or str(date.today().year)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "ok": False,
        "tag": tag,
        "engine": {"version": VERSION, "rule_version": RULE_VERSION},
        "intent_flag": INTENT_FLAG,
        "codes": codes,
        "symbols": {},
        "disclaimer": "研究事件≠买卖建议；NOT_REAL_INTENT",
    }

    all_ok = True
    for code in codes:
        print(f"[events] {code} loading…", flush=True)
        day_bars, funds, ready = load_symbol_day_fund(
            code, stockdb_home=args.stockdb_home,
        )
        if not day_bars:
            all_ok = False
            summary["symbols"][code] = {
                "ok": False,
                "error": "no_bars",
                "preflight": {
                    "ok": ready.get("ok"),
                    "hint": ready.get("hint"),
                    "error": ready.get("error"),
                },
            }
            print(f"[events] {code} FAIL no_bars hint={ready.get('hint')}", flush=True)
            continue
        res = walk_symbol_events(
            code,
            day_bars,
            funds,
            lookback_trading_days=int(args.days),
        )
        events_path = out_dir / f"{res.get('code')}_{tag}.jsonl"
        n_ev = write_jsonl(events_path, res.get("events") or [])
        # 另存精简快照摘要，避免巨大 JSON
        snap_path = out_dir / f"{res.get('code')}_{tag}_snapshots.jsonl"
        slim = []
        for s in res.get("snapshots") or []:
            slim.append({
                "code": s.get("code"),
                "asof": s.get("asof"),
                "tracks": s.get("tracks"),
                "r_1": s.get("r_1"),
                "r_5": s.get("r_5"),
                "r_10": s.get("r_10"),
                "r_20": s.get("r_20"),
                "chip_phase": (s.get("chip_model") or {}).get("phase"),
                "mrs_proxy": (s.get("capital") or {}).get("mrs_proxy"),
                "conflict_class": s.get("conflict_class"),
            })
        write_jsonl(snap_path, slim)
        pack = {
            "ok": bool(res.get("ok")),
            "coverage": res.get("coverage"),
            "event_stats": res.get("event_stats"),
            "events_path": str(events_path),
            "snapshots_path": str(snap_path),
            "n_events": n_ev,
            "version": res.get("version"),
            "rule_version": res.get("rule_version"),
        }
        summary["symbols"][code] = pack
        if not res.get("ok"):
            all_ok = False
        cov = res.get("coverage") or {}
        print(
            f"[events] {code} ok={res.get('ok')} days={cov.get('n_eval_days')} "
            f"events={n_ev} fund={cov.get('fund_align_rate')} "
            f"chip={cov.get('chip_model_ok_rate')}",
            flush=True,
        )

    summary["ok"] = all_ok and bool(summary["symbols"])
    summary_path = out_dir / f"summary_{tag}.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[events] summary → {summary_path}", flush=True)
    print(f"[events] ALL {'PASS' if summary['ok'] else 'FAIL'}", flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
