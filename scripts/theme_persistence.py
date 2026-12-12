"""题材 TopN 连续上榜持续度 CLI。

用法：
  python scripts/theme_persistence.py --n 20 --top-n 10
  python scripts/theme_persistence.py --date 20261117 --n 20 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="TopN 连续上榜持续度主线")
    ap.add_argument("--date", default=None)
    ap.add_argument("--n", type=int, default=20, help="回看交易日数")
    ap.add_argument("--top-n", type=int, default=10, help="每日榜截断")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    out = tr.get_theme_persistence(date=args.date, n=args.n, top_n=args.top_n)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
        return 0 if out.get("ok") else 1

    def _yi(v):
        if v is None:
            return None
        try:
            return round(float(v) / 1e8, 4)
        except (TypeError, ValueError):
            return None

    def _brief(t):
        if not t:
            return None
        return {
            "label": t.get("label"),
            "streak": t.get("streak"),
            "max_streak": t.get("max_streak"),
            "days_in_top": t.get("days_in_top"),
            "mean_turnover": t.get("mean_turnover"),
            "avg_turnover": t.get("avg_turnover"),
            "hsl_board_n": t.get("hsl_board_n"),
            "net_inflow_yi": _yi(t.get("net_inflow")),
            "super_inflow_yi": _yi(t.get("super_inflow")),
            "big_inflow_yi": _yi(t.get("big_inflow")),
            "large_force_yi": _yi(t.get("large_force_inflow")),
            "fund_hit": t.get("fund_hit"),
            "rank": t.get("rank"),
            "tag": t.get("tag"),
            "active": t.get("active"),
        }

    print(
        json.dumps(
            {
                "trade_date": out.get("trade_date"),
                "n": out.get("n"),
                "top_n": out.get("top_n"),
                "degraded": out.get("degraded"),
                "degraded_reason": out.get("degraded_reason"),
                "missing_dates": out.get("missing_dates"),
                "fund": out.get("fund"),
                "window_longest": _brief(out.get("strongest")),
                "active_leader": _brief(out.get("active_leader")),
                "top10_by_max_streak": [
                    _brief(t) for t in (out.get("themes") or [])[:10]
                ],
                "leaders_n": len(out.get("leaders") or []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
