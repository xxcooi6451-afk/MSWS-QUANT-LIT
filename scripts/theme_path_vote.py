"""涨停 × 题材路径相似投票 CLI。

用法：
  python scripts/theme_path_vote.py --date 20261113
  python scripts/theme_path_vote.py --date 20261113 --mode board --w 10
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
    ap = argparse.ArgumentParser(description="题材路径共振投票")
    ap.add_argument("--date", default=None)
    ap.add_argument("--mode", default=None, choices=["count", "score", "board"])
    ap.add_argument("--w", type=int, default=None, help="窗口交易日数")
    ap.add_argument("--json", action="store_true", help="打印完整 JSON")
    args = ap.parse_args()

    out = tr.get_path_vote(date=args.date, window=args.w, mode=args.mode)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
        return 0 if out.get("ok") else 1

    strongest = out.get("strongest") or {}
    print(
        json.dumps(
            {
                "trade_date": out.get("trade_date"),
                "degraded": out.get("degraded"),
                "degraded_reason": out.get("degraded_reason"),
                "zt_count": out.get("zt_count"),
                "universe_size": out.get("universe_size"),
                "theme_paths_ready": out.get("theme_paths_ready"),
                "n_assigned": out.get("n_assigned"),
                "n_skipped": len(out.get("skipped") or []),
                "strongest": strongest,
                "top5": (out.get("themes") or [])[:5],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
