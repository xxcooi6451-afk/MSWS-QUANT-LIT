"""近 N 日 path_vote 日批落盘（可断点续跑）。

用法：
  python scripts/theme_path_vote_batch.py --days 20
  python scripts/theme_path_vote_batch.py --start 20261019 --end 20261117
  python scripts/theme_path_vote_batch.py --days 20 --force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402

OUT_DIR = os.environ.get(
    "VIBE_THEME_PATH_VOTE_DIR",
    str(_REPO / "outputs" / "theme_path_vote"),
)


def _d8(s: str) -> str:
    return str(s or "").replace("-", "")[:8]


def _pick_dates(start: str | None, end: str | None, days: int) -> list[str]:
    all_d = tr.list_ladder_dates(limit=max(days + 5, 60))
    if start or end:
        s = _d8(start) if start else "00000000"
        e = _d8(end) if end else "99999999"
        return [d for d in all_d if s <= d <= e]
    return all_d[-days:] if days and len(all_d) > days else all_d


def run_one(d8: str) -> dict:
    out = tr.get_path_vote(date=d8)
    # 瘦身落盘：去掉大字段
    slim = {
        "ok": out.get("ok"),
        "as_of": out.get("as_of") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trade_date": out.get("trade_date"),
        "degraded": out.get("degraded"),
        "degraded_reason": out.get("degraded_reason"),
        "window": out.get("window"),
        "method": out.get("method"),
        "mode": out.get("mode"),
        "s_min": out.get("s_min"),
        "zt_count": out.get("zt_count"),
        "universe_size": out.get("universe_size"),
        "theme_paths_ready": out.get("theme_paths_ready"),
        "n_assigned": out.get("n_assigned"),
        "strongest": out.get("strongest"),
        "themes": (out.get("themes") or [])[:10],
        "n_skipped": len(out.get("skipped") or []),
        "skipped_reasons": {},
    }
    for sk in out.get("skipped") or []:
        r = str(sk.get("reason") or "unknown")
        slim["skipped_reasons"][r] = slim["skipped_reasons"].get(r, 0) + 1
    return slim


def main() -> int:
    ap = argparse.ArgumentParser(description="path_vote 日批落盘")
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="覆盖已有 JSON")
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    dates = _pick_dates(args.start, args.end, args.days)
    if not dates:
        print("[fail] 无可用天梯日期")
        return 1

    print(f"[batch] dates={len(dates)} {dates[0]}→{dates[-1]} out={args.out}")
    done = skipped = failed = 0
    for d8 in dates:
        path = Path(args.out) / f"{d8}.json"
        if path.is_file() and not args.force:
            skipped += 1
            print(f"  skip {d8} (exists)")
            continue
        try:
            slim = run_one(d8)
            with path.open("w", encoding="utf-8") as f:
                json.dump(slim, f, ensure_ascii=False, indent=2, default=str)
            st = slim.get("strongest") or {}
            print(
                f"  ok   {d8} assigned={slim.get('n_assigned')} "
                f"top={st.get('theme') or '-'} votes={st.get('votes')} "
                f"degraded={slim.get('degraded')}"
            )
            done += 1
        except Exception as e:
            failed += 1
            print(f"  fail {d8}: {e}")
            err = {"ok": False, "trade_date": tr._ymd(d8), "error": str(e)}
            with path.open("w", encoding="utf-8") as f:
                json.dump(err, f, ensure_ascii=False, indent=2)

    print(f"[done] wrote={done} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
