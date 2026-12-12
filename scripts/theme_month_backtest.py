"""近一月题材晋级命中 → 组合回测（本地 TDX 日线）。

流程：
  1) 扫描 outputs/lianban 近窗交易日，按「次日连板晋级」收集命中代码
  2) 写出 sample / pool_hits
  3) BacktestService engine_version=portfolio + data_source=tdx

用法：
  python scripts/theme_month_backtest.py
  python scripts/theme_month_backtest.py --start 20261019 --end 20261117
  python scripts/theme_month_backtest.py --max-codes 30
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _d8(s: str) -> str:
    return str(s or "").replace("-", "")[:8]


def _ymd(d8: str) -> str:
    d = _d8(d8)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _list_dates(lianban_dir: str) -> list[str]:
    out = []
    for path in Path(lianban_dir).iterdir():
        name = path.name
        if not name.startswith("lianban_ladder_"):
            continue
        if any(x in name for x in ("latest", "range", "daily")):
            continue
        m = re.search(r"(\d{8})", name)
        if m:
            out.append(m.group(1))
    return sorted(set(out))


def _load_ladder(lianban_dir: str, d8: str) -> dict[str, dict]:
    path = Path(lianban_dir) / f"lianban_ladder_{d8}.csv"
    if not path.is_file():
        return {}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            code = "".join(ch for ch in str(r.get("code") or "") if ch.isdigit())[-6:]
            if len(code) != 6:
                continue
            rows[code] = {
                "code": code,
                "name": r.get("name") or "",
                "lbts": int(float(r.get("lbts") or 0)),
                "theme": (r.get("theme") or "").strip(),
            }
    return rows


def collect_promote_hits(
    lianban_dir: str,
    *,
    start: str,
    end: str,
) -> dict:
    dates = [d for d in _list_dates(lianban_dir) if _d8(start) <= d <= _d8(end)]
    day_hits: list[dict] = []
    hit_counter: Counter[str] = Counter()
    themes: Counter[str] = Counter()

    for i, asof in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        a = _load_ladder(lianban_dir, asof)
        b = _load_ladder(lianban_dir, nxt)
        hits = []
        for code, row in a.items():
            nb = b.get(code)
            if not nb:
                continue
            asof_lb = int(row["lbts"])
            next_lb = int(nb["lbts"])
            ok = next_lb >= asof_lb + 1 if asof_lb >= 1 else next_lb >= 1
            if ok:
                hits.append(code)
                hit_counter[code] += 1
                th = row.get("theme") or nb.get("theme") or ""
                if th:
                    themes[th.split("+")[0]] += 1
        day_hits.append(
            {
                "asof": _ymd(asof),
                "next": _ymd(nxt),
                "n_asof": len(a),
                "n_hits": len(hits),
                "hit_codes": hits,
                "hit_rate": round(len(hits) / len(a), 4) if a else None,
            }
        )

    # 按命中频次排序取代码
    codes = [c for c, _ in hit_counter.most_common()]
    return {
        "start": _ymd(dates[0]) if dates else "",
        "end": _ymd(dates[-1]) if dates else "",
        "trade_days": dates,
        "n_pairs": max(0, len(dates) - 1),
        "day_hits": day_hits,
        "hit_counter": dict(hit_counter),
        "theme_top": themes.most_common(15),
        "codes": codes,
        "n_unique_hits": len(codes),
        "avg_daily_hit_rate": (
            round(
                sum(d["hit_rate"] for d in day_hits if d["hit_rate"] is not None)
                / max(1, sum(1 for d in day_hits if d["hit_rate"] is not None)),
                4,
            )
            if day_hits
            else None
        ),
    }


def _norm_portfolio_code(code: str) -> str:
    c = "".join(ch for ch in str(code) if ch.isdigit())[-6:]
    if c.startswith(("5", "6", "9")):
        return "sh" + c
    if c.startswith(("0", "1", "2", "3")):
        return "sz" + c
    if c.startswith(("4", "8")):
        return "bj" + c
    return c


def _filter_codes_full_bars(
    codes: list[str], *, start: str, end: str
) -> tuple[list[str], dict]:
    """只保留区间内日线根数达到最大完整覆盖的标的，避免 portfolio 长度不一致。"""
    from quant.data.providers.tdx_local import read_day_bars

    lengths: dict[str, int] = {}
    kept_map: dict[str, int] = {}
    for code in codes:
        pc = _norm_portfolio_code(code)
        try:
            bars = read_day_bars(pc, start, end)
        except Exception:
            bars = []
        n = len(bars or [])
        lengths[pc] = n
        if n > 0:
            kept_map[pc] = n
    if not kept_map:
        return [], {"lengths": lengths, "target": 0}
    # 优先保留根数最多的那一档（完整交易日覆盖）
    freq = Counter(kept_map.values())
    target = min(freq.items(), key=lambda kv: (-kv[0], -kv[1]))[0]
    full = [c for c, n in kept_map.items() if n == target]
    return full, {"lengths": lengths, "target": target, "n_full": len(full)}


def run_portfolio_backtest(
    codes: list[str],
    *,
    start: str,
    end: str,
    cash: float,
    out_dir: Path,
) -> dict:
    from quant.services import BacktestService

    port_codes, cov = _filter_codes_full_bars(codes, start=start, end=end)
    if not port_codes:
        raise RuntimeError(f"无完整日线覆盖的代码: {cov}")
    print(
        json.dumps(
            {
                "bar_filter": {
                    "input": len(codes),
                    "kept": len(port_codes),
                    "target_bars": cov.get("target"),
                }
            },
            ensure_ascii=False,
        )
    )

    cfg = {
        "engine_version": "portfolio",
        "data_source": "tdx",
        "start": start,
        "end": end,
        "cash": cash,
        "fee": 0.03,  # 前端常用百分数口径 → fee_rate 0.0003
        "slippage": 0.1,
        "max_order_value_pct": 1.0,
        "max_position_pct": 0.25,
        "portfolio": {
            "codes": port_codes,
            "mode": "equal_weight",
        },
        "universe_id": f"theme_promote_{_d8(start)}_{_d8(end)}",
        "submit_to_store": False,
        "evaluate_integrity": False,
    }
    svc = BacktestService()
    rec = svc.run(cfg)
    # 落盘
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = rec.get("id") or f"theme_month_{_d8(start)}_{_d8(end)}"
    path = out_dir / f"{rid}.json"
    # 精简大字段便于阅读
    slim = {
        "id": rec.get("id"),
        "engine_version": rec.get("engine_version"),
        "data_source": rec.get("data_source"),
        "symbol": rec.get("symbol"),
        "start": rec.get("start"),
        "end": rec.get("end"),
        "strategy": rec.get("strategy"),
        "metrics": rec.get("metrics") or rec.get("Metrics"),
        "n_nav": len(rec.get("nav") or rec.get("NAV") or []),
        "n_trades": len(rec.get("trades") or []),
        "portfolio_codes": port_codes,
        "cash": cash,
    }
    # 保留完整记录
    full_path = out_dir / f"{rid}_full.json"
    with full_path.open("w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2, default=str)
    with path.open("w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False, indent=2, default=str)
    slim["path"] = str(path)
    slim["full_path"] = str(full_path)
    return slim


def main() -> int:
    ap = argparse.ArgumentParser(description="近一月题材晋级命中组合回测")
    ap.add_argument("--start", default="20261019")
    ap.add_argument("--end", default="20261117")
    ap.add_argument("--max-codes", type=int, default=40, help="命中代码上限（按频次）")
    ap.add_argument("--min-hits", type=int, default=1, help="至少晋级次数")
    ap.add_argument("--cash", type=float, default=1_000_000)
    ap.add_argument(
        "--lianban-dir",
        default=os.environ.get("VIBE_LIANBAN_DIR", str(_REPO / "outputs" / "lianban")),
    )
    ap.add_argument(
        "--out-dir",
        default=str(_REPO / "outputs" / "theme_verify" / "month_backtest"),
    )
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args()

    stats = collect_promote_hits(args.lianban_dir, start=args.start, end=args.end)
    codes = [c for c, n in stats["hit_counter"].items() if n >= args.min_hits]
    # hit_counter 无序，按频次
    codes = sorted(codes, key=lambda c: (-stats["hit_counter"][c], c))
    codes = codes[: max(1, args.max_codes)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "ok": True,
        "source": "theme_promote_month",
        "start": stats["start"],
        "end": stats["end"],
        "n_pairs": stats["n_pairs"],
        "avg_daily_hit_rate": stats["avg_daily_hit_rate"],
        "n_unique_hits": stats["n_unique_hits"],
        "selected_codes": codes,
        "hit_counter": {c: stats["hit_counter"][c] for c in codes},
        "theme_top": stats["theme_top"],
        "day_hits": stats["day_hits"],
        "portfolio": {"codes": [_norm_portfolio_code(c) for c in codes]},
        "universe_id": f"theme_promote_{_d8(args.start)}_{_d8(args.end)}",
    }
    sample_path = out_dir / f"sample_{_d8(args.start)}_{_d8(args.end)}.json"
    sample_path.write_text(
        json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "window": f"{stats['start']} ~ {stats['end']}",
                "trade_days": len(stats["trade_days"]),
                "pairs": stats["n_pairs"],
                "avg_daily_hit_rate": stats["avg_daily_hit_rate"],
                "unique_hits": stats["n_unique_hits"],
                "selected": len(codes),
                "top_themes": stats["theme_top"][:5],
                "sample_path": str(sample_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.skip_backtest:
        return 0
    if not codes:
        print("[fail] 无晋级命中代码")
        return 1

    try:
        slim = run_portfolio_backtest(
            codes,
            start=stats["start"],
            end=stats["end"],
            cash=args.cash,
            out_dir=out_dir,
        )
    except Exception as exc:
        print("[backtest_error]", type(exc).__name__, str(exc))
        return 2

    metrics = slim.get("metrics") or {}
    print(
        json.dumps(
            {
                "backtest_id": slim.get("id"),
                "data_source": slim.get("data_source"),
                "n_codes": len(slim.get("portfolio_codes") or []),
                "n_nav": slim.get("n_nav"),
                "n_trades": slim.get("n_trades"),
                "note": (
                    "等权买入区间内「曾晋级命中」股票并持有满窗；"
                    "非逐日轮动，存在前视偏差，仅作研究样本"
                ),
                "metrics": {
                    k: metrics.get(k)
                    for k in (
                        "total_return",
                        "annual_return",
                        "max_drawdown",
                        "sharpe",
                        "win_rate",
                        "final_value",
                        "days",
                    )
                    if isinstance(metrics, dict)
                },
                "path": slim.get("path"),
                "full_path": slim.get("full_path"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
