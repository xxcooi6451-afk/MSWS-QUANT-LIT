#!/usr/bin/env python3
"""极端开 vs 开盘买入路径 + 持有 1/2/3/5 日收益风险（多窗）。

入口假设：信号日收盘后入池，次日开盘买入，持有 H 个交易日按收盘卖。
开盘带：弱开<-1% / 甜区[-1,+4%] / 强开(4%,7%] / 极端>7%。

用法:
  python -u scripts/dailyboard_hold_horizon_study.py
  python -u scripts/dailyboard_hold_horizon_study.py --reuse-cache
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "theme_month_research_backtest",
    ROOT / "scripts" / "theme_month_research_backtest.py",
)
_bt = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_bt)

ROW_CACHE = ROOT / "outputs" / "theme_path_vote" / "dailyboard_calib_rows_1y.json"
HOLD_CACHE = ROOT / "outputs" / "theme_path_vote" / "dailyboard_hold_rows_1y.json"
OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_hold_horizon.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_hold_horizon.json"

ASOF_END = "2026-12-07"
WINDOWS = [
    ("Q1_1-3月", "2026-01-01", "2026-03-31"),
    ("Q2_4-6月", "2026-04-01", "2026-06-30"),
    ("Q3_7-9月", "2026-07-01", "2026-09-30"),
    ("Q4_10月至今", "2026-10-01", ASOF_END),
    ("Y1_近一年", "2025-12-08", ASOF_END),
]
HORIZONS = (1, 2, 3, 5)


def _band(op: float | None) -> str:
    if op is None:
        return "unknown"
    if op < -0.01:
        return "弱开<-1%"
    if op <= 0.04:
        return "甜区[-1,+4]"
    if op <= 0.07:
        return "强开(4,7]"
    return "极端>7%"


def _stats(rets: list[float], maes: list[float] | None = None) -> dict[str, Any]:
    n = len(rets)
    if n == 0:
        return {
            "n": 0, "hit": 0.0, "avg": 0.0, "std": 0.0,
            "p10": None, "avg_mae": None, "score": 0.0,
        }
    hit = sum(1 for x in rets if x > 0) / n
    avg = sum(rets) / n
    var = sum((x - avg) ** 2 for x in rets) / n
    std = math.sqrt(var)
    ordered = sorted(rets)
    p10 = ordered[max(0, int(math.floor(0.1 * (n - 1))))]
    avg_mae = (sum(maes) / len(maes)) if maes else None
    # 风险调整：命中 35% + 均收益夹紧 30% + 尾部( p10 ) 20% + 波动惩罚 15%
    avg_term = max(0.0, min(1.0, (avg + 0.02) / 0.08))
    p10_term = max(0.0, min(1.0, (p10 + 0.08) / 0.12)) if p10 is not None else 0.0
    vol_term = max(0.0, 1.0 - min(1.0, std / 0.08))
    score = 0.35 * hit + 0.30 * avg_term + 0.20 * p10_term + 0.15 * vol_term
    if n < 20:
        score *= 0.7
    if n < 10:
        score *= 0.7
    return {
        "n": n,
        "hit": round(hit, 4),
        "avg": round(avg, 6),
        "std": round(std, 6),
        "p10": round(p10, 6) if p10 is not None else None,
        "avg_mae": round(avg_mae, 6) if avg_mae is not None else None,
        "score": round(score, 4),
    }


def _hold_from_open(
    code: str,
    asof: str,
    entry_date: str,
    dates: list[str],
    *,
    max_h: int = 5,
) -> dict[str, Any] | None:
    """次日开盘买入，持有 1..max_h 日收盘卖；MAE=持有期内相对开盘的最低价。"""
    try:
        i0 = dates.index(entry_date)
    except ValueError:
        return None
    need = dates[i0 : i0 + max_h]
    if len(need) < 1:
        return None
    end = need[-1]
    bars = _bt._load_bars(code, asof, end)
    by = {}
    for b in bars:
        ds = str(b.get("date") or b.get("datetime") or "")[:10]
        if ds:
            by[ds] = b
    a = by.get(asof[:10])
    e = by.get(entry_date)
    if not a or not e:
        return None
    ac = float(a.get("close") or 0)
    eo = float(e.get("open") or 0)
    if ac <= 0 or eo <= 0:
        return None
    open_prem = eo / ac - 1.0
    out: dict[str, Any] = {
        "code": code,
        "asof": asof,
        "entry": entry_date,
        "open_premium": round(open_prem, 6),
        "band": _band(open_prem),
        # 昨收口径（易夸大极端开）
        "vs_prior_close_d1": round(float(e.get("close") or 0) / ac - 1.0, 6)
        if float(e.get("close") or 0) > 0
        else None,
    }
    # 开盘买入路径
    running_low = float(e.get("low") or eo)
    for h in range(1, max_h + 1):
        if i0 + h - 1 >= len(dates):
            break
        d = dates[i0 + h - 1]
        b = by.get(d)
        if not b or float(b.get("close") or 0) <= 0:
            break
        cl = float(b["close"])
        lo = float(b.get("low") or cl)
        if h == 1:
            running_low = lo
        else:
            running_low = min(running_low, lo)
        ret = cl / eo - 1.0
        mae = running_low / eo - 1.0
        out[f"hold{h}"] = round(ret, 6)
        out[f"mae{h}"] = round(mae, 6)
    return out


def build_hold_rows(*, reuse: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if reuse and HOLD_CACHE.is_file():
        payload = json.loads(HOLD_CACHE.read_text(encoding="utf-8"))
        rows = payload.get("rows") or []
        if rows:
            print(f"reuse hold cache n={len(rows)}", flush=True)
            return rows, payload.get("meta") or {}

    if not ROW_CACHE.is_file():
        raise FileNotFoundError(f"missing {ROW_CACHE}; run score calibration first")
    base = json.loads(ROW_CACHE.read_text(encoding="utf-8"))
    src = base.get("rows") or []
    # rebuild date calendar from persistence
    persist = _bt.build_local_fund_persistence(n=280, top_n=30, end=ASOF_END)
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    next_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    print(f"[1/2] expand holds from {len(src)} signal rows", flush=True)
    out: list[dict[str, Any]] = []
    miss = 0
    for i, r in enumerate(src):
        asof = str(r.get("date") or "")[:10]
        entry = next_map.get(asof)
        code = str(r.get("leader_code") or "")
        if not entry or not code:
            miss += 1
            continue
        row = _hold_from_open(code, asof, entry, dates, max_h=max(HORIZONS))
        if not row or "hold1" not in row:
            miss += 1
            continue
        row["streak"] = r.get("streak")
        row["blend"] = r.get("blend")
        row["theme_score"] = r.get("theme_score")
        row["tier"] = r.get("tier")
        out.append(row)
        if (i + 1) % 200 == 0:
            print(f"  …{i+1}/{len(src)}", flush=True)
    meta = {
        "n": len(out),
        "missing": miss,
        "source_n": len(src),
        "date_first": dates[0] if dates else None,
        "date_last": dates[-1] if dates else None,
    }
    HOLD_CACHE.write_text(
        json.dumps({"meta": meta, "rows": out}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  wrote {HOLD_CACHE} n={len(out)} miss={miss}", flush=True)
    return out, meta


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_band: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_band.setdefault(str(r.get("band") or "unknown"), []).append(r)

    band_order = ["弱开<-1%", "甜区[-1,+4]", "强开(4,7]", "极端>7%"]
    band_table = []
    for b in band_order:
        xs = by_band.get(b) or []
        # 昨收口径 d1 vs 开盘买入 hold1
        prior = [
            float(r["vs_prior_close_d1"])
            for r in xs
            if r.get("vs_prior_close_d1") is not None
        ]
        from_open = [float(r["hold1"]) for r in xs if r.get("hold1") is not None]
        mae1 = [float(r["mae1"]) for r in xs if r.get("mae1") is not None]
        band_table.append({
            "band": b,
            "n": len(xs),
            "vs_prior_close": _stats(prior),
            "buy_at_open_d1": _stats(from_open, mae1),
        })

    horizon_table = []
    for h in HORIZONS:
        rets = [float(r[f"hold{h}"]) for r in rows if r.get(f"hold{h}") is not None]
        maes = [float(r[f"mae{h}"]) for r in rows if r.get(f"mae{h}") is not None]
        horizon_table.append({"horizon": h, **_stats(rets, maes)})

    # 甜区子集持有期（更贴近可执行）
    sweet = [r for r in rows if r.get("band") == "甜区[-1,+4]"]
    sweet_h = []
    for h in HORIZONS:
        rets = [float(r[f"hold{h}"]) for r in sweet if r.get(f"hold{h}") is not None]
        maes = [float(r[f"mae{h}"]) for r in sweet if r.get(f"mae{h}") is not None]
        sweet_h.append({"horizon": h, **_stats(rets, maes)})

    # streak3 ∩ 甜区
    s3_sweet = [
        r for r in sweet
        if int(r.get("streak") or 0) == 3
    ]
    s3_h = []
    for h in HORIZONS:
        rets = [float(r[f"hold{h}"]) for r in s3_sweet if r.get(f"hold{h}") is not None]
        maes = [float(r[f"mae{h}"]) for r in s3_sweet if r.get(f"mae{h}") is not None]
        s3_h.append({"horizon": h, **_stats(rets, maes)})

    best_all = max(horizon_table, key=lambda x: x["score"]) if horizon_table else None
    best_sweet = max(sweet_h, key=lambda x: x["score"]) if sweet_h else None
    best_s3 = max(s3_h, key=lambda x: x["score"]) if s3_h else None

    return {
        "bands": band_table,
        "hold_all": horizon_table,
        "hold_sweet": sweet_h,
        "hold_streak3_sweet": s3_h,
        "best_all": best_all,
        "best_sweet": best_sweet,
        "best_streak3_sweet": best_s3,
    }


def _md(payload: dict[str, Any]) -> str:
    y1 = payload["windows"]["Y1_近一年"]
    lines = [
        "# 开盘带 · 持有天数 多窗研究",
        "",
        f"- 入口：次日**开盘买入**，持有 H 日收盘卖（非昨收溢价）",
        f"- 样本：确认主线龙头 · 近一年 n={payload['meta'].get('n')}",
        "",
        "## 先读结论",
        "",
        f"- **极端开（>7%）**：昨收口径命中会被抬高；开盘买入当日路径见下表——一般**不追市价**。",
        f"- **全样本最优持有**：H={y1['best_all']['horizon']} "
        f"（命中 {y1['best_all']['hit']*100:.1f}% · 均 {y1['best_all']['avg']*100:.2f}% · "
        f"p10 {y1['best_all']['p10']*100:.2f}% · 分 {y1['best_all']['score']:.3f}）"
        if y1.get("best_all") else "- 全样本最优持有：—",
        f"- **甜区可执行最优**：H={y1['best_sweet']['horizon']} "
        f"（命中 {y1['best_sweet']['hit']*100:.1f}% · 均 {y1['best_sweet']['avg']*100:.2f}% · "
        f"p10 {y1['best_sweet']['p10']*100:.2f}%）"
        if y1.get("best_sweet") else "",
        f"- **连3∩甜区最优**：H={y1['best_streak3_sweet']['horizon']} "
        f"（命中 {y1['best_streak3_sweet']['hit']*100:.1f}% · 均 {y1['best_streak3_sweet']['avg']*100:.2f}%）"
        if y1.get("best_streak3_sweet") else "",
        "",
        "## 近一年：开盘带（昨收口径 vs 开盘买入）",
        "",
        "| 开盘带 | n | 昨收→次收命中 | 昨收均溢价 | 开盘买→当日收命中 | 开盘买均收益 | 当日MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b in y1["bands"]:
        vp = b["vs_prior_close"]
        bo = b["buy_at_open_d1"]
        lines.append(
            f"| {b['band']} | {b['n']} | {vp['hit']*100:.1f}% | {vp['avg']*100:.2f}% | "
            f"{bo['hit']*100:.1f}% | {bo['avg']*100:.2f}% | "
            f"{(bo['avg_mae']*100 if bo['avg_mae'] is not None else 0):.2f}% |"
        )
    lines.extend([
        "",
        "## 近一年：持有天数（开盘买入）",
        "",
        "| 集合 | H | n | 命中 | 均收益 | std | p10 | 均MAE | 综合分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, key in (
        ("全样本", "hold_all"),
        ("甜区", "hold_sweet"),
        ("连3∩甜区", "hold_streak3_sweet"),
    ):
        for row in y1[key]:
            lines.append(
                f"| {label} | {row['horizon']} | {row['n']} | {row['hit']*100:.1f}% | "
                f"{row['avg']*100:.2f}% | {row['std']*100:.2f}% | "
                f"{(row['p10']*100 if row['p10'] is not None else 0):.2f}% | "
                f"{(row['avg_mae']*100 if row['avg_mae'] is not None else 0):.2f}% | "
                f"{row['score']:.3f} |"
            )
    lines.extend(["", "## 各窗最优持有（甜区）", "", "| 窗 | 最优H | 命中 | 均收益 | p10 | 分 |", "|---|---:|---:|---:|---:|---:|"])
    for wname, w in payload["windows"].items():
        b = w.get("best_sweet") or {}
        if not b:
            continue
        lines.append(
            f"| {wname} | {b.get('horizon')} | {b.get('hit',0)*100:.1f}% | "
            f"{b.get('avg',0)*100:.2f}% | {(b.get('p10') or 0)*100:.2f}% | {b.get('score',0):.3f} |"
        )
    lines.extend([
        "",
        "## 落地建议",
        "",
        "- 极端开：研究展示可用昨收溢价，**实盘不按开盘市价追**；等回踩或放弃。",
        "- 默认持有：甜区开盘买入后以 **T+1～T+2（H=1～2）** 为主；连3样本可偏 H=1 落袋。",
        "- 与 playbook 一致：半日转弱/MAE 止损优先于死扛到第 5 日。",
        "- NOT_REAL_INTENT",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()
    try:
        rows, meta = build_hold_rows(reuse=args.reuse_cache)
    except Exception as exc:
        print("fail", exc, flush=True)
        return 1
    print("[2/2] windows", flush=True)
    windows = {}
    for wname, lo, hi in WINDOWS:
        sliced = [r for r in rows if lo <= str(r["asof"])[:10] <= hi]
        windows[wname] = analyze(sliced)
        bs = windows[wname].get("best_sweet") or {}
        print(
            f"  {wname} n={len(sliced)} sweet_best_H={bs.get('horizon')} "
            f"hit={bs.get('hit')} avg={bs.get('avg')}",
            flush=True,
        )
    payload = {"meta": meta, "windows": windows}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(payload), encoding="utf-8")
    y1 = windows["Y1_近一年"]
    print(
        "Y1 extreme buy_open",
        next(b for b in y1["bands"] if b["band"].startswith("极端")),
        flush=True,
    )
    print("Y1 best_sweet", y1.get("best_sweet"), flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
