"""路径共振无前视轮动回测。

口径（与满窗晋级样本不同）：
  - 仅用 t 日收盘可知的 path_vote strongest 归属股
  - t+1 开盘等权买入，t+1 收盘卖出（日度换仓）
  - 缺次日或无归属 → 当日收益记 0（cash）

用法：
  python scripts/theme_path_vote_backtest.py --days 20
  python scripts/theme_path_vote_backtest.py --start 20261021 --end 20261117
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402
from quant.data.providers.tdx_local import read_day_bars  # noqa: E402

VOTE_DIR = os.environ.get(
    "VIBE_THEME_PATH_VOTE_DIR",
    str(_REPO / "outputs" / "theme_path_vote"),
)
OUT_DIR = str(Path(VOTE_DIR) / "backtest")


def _d8(s: str) -> str:
    return str(s or "").replace("-", "")[:8]


def _ymd(d8: str) -> str:
    d = _d8(d8)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _load_vote(d8: str) -> dict[str, Any]:
    path = Path(VOTE_DIR) / f"{d8}.json"
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return tr.get_path_vote(date=d8)


def _open_close_ret(code: str, day: str) -> float | None:
    ymd = _ymd(day)
    try:
        bars = read_day_bars(code, ymd, ymd)
    except Exception:
        return None
    if not bars:
        return None
    b = bars[0]
    try:
        o, c = float(b["open"]), float(b["close"])
    except (TypeError, ValueError, KeyError):
        return None
    if o <= 0:
        return None
    return c / o - 1.0


def run_backtest(dates: list[str], *, max_names: int = 8) -> dict[str, Any]:
    equity = 1.0
    curve = [{"date": dates[0], "equity": 1.0, "ret": 0.0, "n": 0, "theme": None}]
    days = []
    for i, d8 in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        pv = _load_vote(d8)
        st = pv.get("strongest") if isinstance(pv.get("strongest"), dict) else None
        theme = (st or {}).get("theme")
        stocks = list((st or {}).get("stocks") or [])[: max(1, max_names)]
        codes = [
            "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
            for s in stocks
        ]
        codes = [c for c in codes if len(c) == 6]

        rets = []
        used = []
        for c in codes:
            r = _open_close_ret(c, nxt)
            if r is None:
                continue
            rets.append(r)
            used.append({"code": c, "ret": round(r, 6)})

        if rets:
            day_ret = sum(rets) / len(rets)
            note = ""
        else:
            day_ret = 0.0
            note = "no_bars" if codes else "no_assignment"

        equity *= 1.0 + day_ret
        row = {
            "asof": d8,
            "trade": nxt,
            "theme": theme,
            "n_signal": len(codes),
            "n_traded": len(rets),
            "ret": round(day_ret, 6),
            "equity": round(equity, 6),
            "note": note,
            "legs": used,
        }
        days.append(row)
        curve.append(
            {
                "date": nxt,
                "equity": round(equity, 6),
                "ret": round(day_ret, 6),
                "n": len(rets),
                "theme": theme,
            }
        )

    rets = [d["ret"] for d in days]
    n = len(rets)
    wins = sum(1 for r in rets if r > 0)
    total_ret = equity - 1.0
    avg = sum(rets) / n if n else 0.0
    # 简易年化：按交易日
    ann = (equity ** (252 / n) - 1.0) if n and equity > 0 else None
    return {
        "ok": True,
        "as_of": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "path_vote_strongest_t_to_t1_open_close",
        "look_ahead": False,
        "note": (
            "仅用 t 日 path_vote；t+1 开→收等权；"
            "与 theme_month_backtest 满窗晋级口径不同"
        ),
        "start": dates[0],
        "end": dates[-1],
        "n_days": n,
        "total_return": round(total_ret, 6),
        "avg_day_return": round(avg, 6),
        "win_rate": round(wins / n, 4) if n else None,
        "ann_return_approx": round(ann, 6) if ann is not None else None,
        "final_equity": round(equity, 6),
        "days": days,
        "equity_curve": curve,
    }


def _write_md(rep: dict[str, Any], path: str) -> None:
    lines = [
        "# 路径共振无前视回测",
        "",
        f"- 生成：`{rep['as_of']}`",
        f"- 区间：{rep['start']} → {rep['end']}（{rep['n_days']} 个交易对）",
        f"- 口径：{rep['method']}（look_ahead={rep['look_ahead']}）",
        f"- 总收益：{rep['total_return']:.2%} · "
        f"日均 {rep['avg_day_return']:.2%} · 胜率 {rep['win_rate']}",
        f"- 近似年化：{rep.get('ann_return_approx')}",
        "",
        "> 与 `theme_month_backtest`（曾晋级全集满窗持有）不同："
        "本脚本逐日换仓、无前视。",
        "",
        "| asof | trade | theme | n | ret | equity |",
        "|------|-------|-------|---|-----|--------|",
    ]
    lines.extend(
        f"| {d['asof']} | {d['trade']} | {d.get('theme') or '-'} | "
        f"{d['n_traded']} | {d['ret']:.4f} | {d['equity']:.4f} |"
        for d in rep["days"]
    )
    lines.append("")
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description="path_vote 无前视回测")
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--max-names", type=int, default=8)
    args = ap.parse_args()

    all_d = tr.list_ladder_dates(limit=max(args.days + 5, 60))
    if args.start or args.end:
        s = _d8(args.start) if args.start else "00000000"
        e = _d8(args.end) if args.end else "99999999"
        dates = [d for d in all_d if s <= d <= e]
    else:
        dates = all_d[-args.days :] if len(all_d) > args.days else all_d

    if len(dates) < 2:
        print("[fail] 交易日不足")
        return 1

    print(f"[bt] {dates[0]}→{dates[-1]} n={len(dates)}")
    rep = run_backtest(dates, max_names=args.max_names)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jp = str(Path(OUT_DIR) / f"bt_{stamp}.json")
    mp = str(Path(OUT_DIR) / f"bt_{stamp}.md")
    latest_j = str(Path(OUT_DIR) / "latest.json")
    latest_m = str(Path(OUT_DIR) / "latest.md")
    for p in (jp, latest_j):
        with Path(p).open("w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    _write_md(rep, mp)
    _write_md(rep, latest_m)
    print(
        json.dumps(
            {
                "total_return": rep["total_return"],
                "avg_day_return": rep["avg_day_return"],
                "win_rate": rep["win_rate"],
                "ann_return_approx": rep["ann_return_approx"],
                "n_days": rep["n_days"],
                "report_md": latest_m,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
