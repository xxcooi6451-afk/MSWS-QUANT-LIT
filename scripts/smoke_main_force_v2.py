"""V2.0 收口一键验收：StockDB 健康 + 三市场样本主力分析。

用法::

    python -m scripts.smoke_main_force_v2
    python -m scripts.smoke_main_force_v2 --include-micro

退出码：0=全绿；1=健康或任一样本失败。不写交易建议。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


SAMPLES = ("600519", "300750", "688981")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--include-micro",
        action="store_true",
        help="单票懒加载微观层（批量禁开；本机常 empty）",
    )
    ap.add_argument("--json", action="store_true", help="整包 JSON 输出")
    args = ap.parse_args(argv)

    from quant.analysis.main_force_behavior import RULE_VERSION, VERSION
    from quant.data.providers.stockdb_local import health_check, smoke_stockdb
    from quant.services.stock_analysis import build_stock_analysis

    report: dict = {
        "engine": {"version": VERSION, "rule_version": RULE_VERSION},
        "health": {},
        "smoke": {},
        "samples": {},
        "ok": False,
    }

    health = health_check()
    report["health"] = {
        "ok": bool(health.get("ok")),
        "diagnosis": health.get("diagnosis"),
        "stuck_not_listening": health.get("stuck_not_listening"),
        "hint": health.get("hint"),
    }

    smoke = smoke_stockdb("600519")
    report["smoke"] = {
        "ok": bool(smoke.get("ok")),
        "coverage": smoke.get("coverage"),
        "fund_days": smoke.get("fund_days"),
        "hint": smoke.get("hint"),
    }

    all_ok = bool(health.get("ok") and smoke.get("ok"))
    for code in SAMPLES:
        row = build_stock_analysis(code, include_micro=bool(args.include_micro))
        cx = (row.get("layers") or {}).get("context") or {}
        micro = (row.get("layers") or {}).get("microstructure") or {}
        chip = (row.get("layers") or {}).get("chip_dist") or {}
        pack = {
            "ok": bool(row.get("ok")),
            "primary_behavior": row.get("primary_behavior"),
            "confidence": row.get("confidence"),
            "intent_flag": row.get("intent_flag"),
            "rule_version": row.get("rule_version"),
            "context_status": cx.get("status"),
            "board_rank_pct": cx.get("board_rank_pct"),
            "theme_heat": cx.get("theme_heat"),
            "micro_status": micro.get("status"),
            "chip_dist_status": chip.get("status"),
        }
        report["samples"][code] = pack
        if not pack["ok"] or pack.get("intent_flag") != "NOT_REAL_INTENT":
            all_ok = False
        if pack.get("rule_version") != RULE_VERSION:
            all_ok = False

    report["ok"] = all_ok

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"engine {VERSION} / {RULE_VERSION}")
        print(
            "health",
            "OK" if report["health"]["ok"] else "FAIL",
            report["health"].get("diagnosis") or "",
            (report["health"].get("hint") or "")[:60],
        )
        cov = report["smoke"].get("coverage") or {}
        print(
            "smoke",
            "OK" if report["smoke"]["ok"] else "FAIL",
            f"1d={cov.get('1d')} 5m={cov.get('5m')} fund={report['smoke'].get('fund_days')}",
        )
        for code, pack in report["samples"].items():
            print(
                code,
                "OK" if pack["ok"] else "FAIL",
                pack.get("primary_behavior"),
                pack.get("confidence"),
                f"rank={pack.get('board_rank_pct')}",
                f"micro={pack.get('micro_status')}",
                f"chip={pack.get('chip_dist_status')}",
            )
        print("ALL", "PASS" if all_ok else "FAIL")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
