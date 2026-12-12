"""题材验证命中 → 股票池 + 回测样本（本地，可不启 HTTP）。

用法：
  python scripts/theme_verify_to_research.py
  python scripts/theme_verify_to_research.py --asof 2026-11-13 --to-pool
  python scripts/theme_verify_to_research.py --hyp-id <id> --to-pool
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="验证命中接研究池/回测样本")
    ap.add_argument("--asof", help="YYYY-MM-DD / YYYYMMDD")
    ap.add_argument("--hyp-id", help="单条假设 id")
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--to-pool", action="store_true", help="写入 deploy 股票池 (kind=backtest)"
    )
    ap.add_argument(
        "--pools-json",
        default=os.environ.get(
            "VIBE_POOLS_JSON",
            str(_REPO / "deploy" / "data" / "pools.json"),
        ),
    )
    args = ap.parse_args()

    out = tr.export_theme_verify_pool(
        asof=args.asof,
        hyp_id=args.hyp_id,
        name=args.name,
    )
    if not out.get("ok"):
        print("[fail]", out.get("error"))
        return 1

    print(
        json.dumps(
            {
                "members": out.get("n"),
                "path": out.get("path"),
                "sample_path": out.get("sample_path"),
                "sample": out.get("sample"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.to_pool:
        from quant.pool.store import PoolStore

        store = PoolStore(args.pools_json)
        pool = store.create(
            kind="backtest",
            name=out.get("name") or "theme_verify_hits",
            members=out.get("members") or [],
            desc="题材明日验证命中；sample 见 outputs/theme_verify/sample_*.json",
            backtest_cfg={
                "universe_id": (out.get("sample") or {}).get("universe_id"),
                "note": "from theme_verify",
            },
        )
        print(
            "[pool]",
            {
                "id": pool.get("id"),
                "name": pool.get("name"),
                "n": len(pool.get("members") or []),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
