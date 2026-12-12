#!/usr/bin/env python3
"""A股 T+1 约束下的持有出场多窗选优。

买入：信号次日开盘。最早可卖：再下一交易日（T+1）。
对比：T+1开 / T+1收 / T+2收 / T+4收；集合=全样本/甜区/连3∩甜区。

用法:
  python -u scripts/dailyboard_t1_hold_study.py
  python -u scripts/dailyboard_t1_hold_study.py --reuse-cache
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
T1_CACHE = ROOT / "outputs" / "theme_path_vote" / "dailyboard_t1_hold_rows_1y.json"
OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_t1_hold.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_t1_hold.json"

ASOF_END = "2026-12-07"
WINDOWS = [
    ("Q1_1-3月", "2026-01-01", "2026-03-31"),
    ("Q2_4-6月", "2026-04-01", "2026-06-30"),
    ("Q3_7-9月", "2026-07-01", "2026-09-30"),
    ("Q4_10月至今", "2026-10-01", ASOF_END),
    ("Y1_近一年", "2025-12-08", ASOF_END),
]

# 合法出场：相对买入日
EXITS = (
    ("t1_open", "T+1开盘卖"),
    ("t1_close", "T+1收盘卖"),
    ("t2_close", "T+2收盘卖"),
    ("t4_close", "T+4收盘卖"),
)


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
    std = math.sqrt(sum((x - avg) ** 2 for x in rets) / n)
    ordered = sorted(rets)
    p10 = ordered[max(0, int(math.floor(0.1 * (n - 1))))]
    avg_mae = (sum(maes) / len(maes)) if maes else None
    avg_term = max(0.0, min(1.0, (avg + 0.02) / 0.08))
    p10_term = max(0.0, min(1.0, (p10 + 0.08) / 0.12))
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
        "p10": round(p10, 6),
        "avg_mae": round(avg_mae, 6) if avg_mae is not None else None,
        "score": round(score, 4),
    }


def _expand_one(
    code: str,
    asof: str,
    entry: str,
    dates: list[str],
) -> dict[str, Any] | None:
    try:
        i0 = dates.index(entry)
    except ValueError:
        return None
    # 需要 entry..entry+4
    if i0 + 4 >= len(dates):
        end = dates[-1]
    else:
        end = dates[i0 + 4]
    bars = _bt._load_bars(code, asof, end)
    by: dict[str, dict[str, Any]] = {}
    for b in bars:
        ds = str(b.get("date") or b.get("datetime") or "")[:10]
        if ds:
            by[ds] = b
    a = by.get(asof[:10])
    e0 = by.get(entry)
    if not a or not e0:
        return None
    ac = float(a.get("close") or 0)
    eo = float(e0.get("open") or 0)
    if ac <= 0 or eo <= 0:
        return None
    open_prem = eo / ac - 1.0
    out: dict[str, Any] = {
        "code": code,
        "asof": asof,
        "entry": entry,
        "open_premium": round(open_prem, 6),
        "band": _band(open_prem),
        # 不合规对照：买入当日收（T+0）
        "t0_close": None,
        "t1_open": None,
        "t1_close": None,
        "t2_close": None,
        "t4_close": None,
        "mae_t1": None,
        "mae_t2": None,
        "mae_t4": None,
    }
    c0 = float(e0.get("close") or 0)
    if c0 > 0:
        out["t0_close"] = round(c0 / eo - 1.0, 6)
    low = float(e0.get("low") or eo)
    # day1 = T+1
    if i0 + 1 < len(dates):
        d1 = dates[i0 + 1]
        b1 = by.get(d1)
        if b1:
            o1 = float(b1.get("open") or 0)
            c1 = float(b1.get("close") or 0)
            l1 = float(b1.get("low") or c1 or o1)
            low = min(low, l1 if l1 > 0 else low)
            if o1 > 0:
                out["t1_open"] = round(o1 / eo - 1.0, 6)
            if c1 > 0:
                out["t1_close"] = round(c1 / eo - 1.0, 6)
            out["mae_t1"] = round(low / eo - 1.0, 6)
    if i0 + 2 < len(dates):
        d2 = dates[i0 + 2]
        b2 = by.get(d2)
        if b2 and float(b2.get("close") or 0) > 0:
            l2 = float(b2.get("low") or b2["close"])
            low = min(low, l2 if l2 > 0 else low)
            out["t2_close"] = round(float(b2["close"]) / eo - 1.0, 6)
            out["mae_t2"] = round(low / eo - 1.0, 6)
    if i0 + 4 < len(dates):
        d4 = dates[i0 + 4]
        b4 = by.get(d4)
        if b4 and float(b4.get("close") or 0) > 0:
            # MAE 覆盖到 d4：粗略用区间最低
            for j in range(1, 5):
                if i0 + j >= len(dates):
                    break
                bj = by.get(dates[i0 + j])
                if bj:
                    lj = float(bj.get("low") or 0)
                    if lj > 0:
                        low = min(low, lj)
            out["t4_close"] = round(float(b4["close"]) / eo - 1.0, 6)
            out["mae_t4"] = round(low / eo - 1.0, 6)
    return out


def build_rows(*, reuse: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if reuse and T1_CACHE.is_file():
        payload = json.loads(T1_CACHE.read_text(encoding="utf-8"))
        rows = payload.get("rows") or []
        if rows and rows[0].get("t1_close") is not None:
            print(f"reuse t1 cache n={len(rows)}", flush=True)
            return rows, payload.get("meta") or {}
    if not ROW_CACHE.is_file():
        raise FileNotFoundError(str(ROW_CACHE))
    src = json.loads(ROW_CACHE.read_text(encoding="utf-8")).get("rows") or []
    persist = _bt.build_local_fund_persistence(n=280, top_n=30, end=ASOF_END)
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    print(f"[1/2] expand T+1 paths n={len(src)}", flush=True)
    out: list[dict[str, Any]] = []
    miss = 0
    for i, r in enumerate(src):
        asof = str(r.get("date") or "")[:10]
        entry = nxt.get(asof)
        code = str(r.get("leader_code") or "")
        if not entry or not code:
            miss += 1
            continue
        row = _expand_one(code, asof, entry, dates)
        if not row or row.get("t1_close") is None:
            miss += 1
            continue
        row["streak"] = r.get("streak")
        row["blend"] = r.get("blend")
        row["theme_score"] = r.get("theme_score")
        row["tier"] = r.get("tier")
        out.append(row)
        if (i + 1) % 200 == 0:
            print(f"  …{i+1}/{len(src)}", flush=True)
    meta = {"n": len(out), "missing": miss, "source_n": len(src)}
    T1_CACHE.parent.mkdir(parents=True, exist_ok=True)
    T1_CACHE.write_text(
        json.dumps({"meta": meta, "rows": out}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  cached {T1_CACHE} n={len(out)} miss={miss}", flush=True)
    return out, meta


def _subset(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    if name == "all":
        return rows
    if name == "sweet":
        return [r for r in rows if r.get("band") == "甜区[-1,+4]"]
    if name == "s3_sweet":
        return [
            r for r in rows
            if r.get("band") == "甜区[-1,+4]" and int(r.get("streak") or 0) == 3
        ]
    return rows


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sets = (("all", "全样本"), ("sweet", "甜区"), ("s3_sweet", "连3∩甜区"))
    table = []
    for sid, sname in sets:
        xs = _subset(rows, sid)
        for eid, ename in EXITS:
            rets = [float(r[eid]) for r in xs if r.get(eid) is not None]
            mae_key = {
                "t1_open": "mae_t1",
                "t1_close": "mae_t1",
                "t2_close": "mae_t2",
                "t4_close": "mae_t4",
            }[eid]
            maes = [float(r[mae_key]) for r in xs if r.get(mae_key) is not None and r.get(eid) is not None]
            st = _stats(rets, maes)
            # 不合规对照 t0
            table.append({
                "set": sid,
                "set_zh": sname,
                "exit": eid,
                "exit_zh": ename,
                "legal": True,
                **st,
            })
        # t0 illegal control
        rets0 = [float(r["t0_close"]) for r in xs if r.get("t0_close") is not None]
        st0 = _stats(rets0)
        table.append({
            "set": sid,
            "set_zh": sname,
            "exit": "t0_close",
            "exit_zh": "T+0收盘卖(不合规对照)",
            "legal": False,
            **st0,
        })
    legal = [t for t in table if t["legal"] and t["n"] >= 8]
    legal.sort(key=lambda x: (-x["score"], -x["hit"], -x["avg"]))
    # 主推：甜区合法最优；连3甜区合法最优
    best_sweet = next((t for t in legal if t["set"] == "sweet"), None)
    best_s3 = next((t for t in legal if t["set"] == "s3_sweet"), None)
    best_all = next((t for t in legal if t["set"] == "all"), None)
    return {
        "rows": table,
        "best_sweet": best_sweet,
        "best_s3_sweet": best_s3,
        "best_all": best_all,
    }


def _cross(windows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """跨窗：只评合法 exit×set。"""
    keys: set[tuple[str, str]] = set()
    for w in windows.values():
        for r in w["rows"]:
            if r["legal"]:
                keys.add((r["set"], r["exit"]))
    out = []
    for set_id, exit_id in keys:
        scores = []
        wins = 0
        per = {}
        name = ""
        for wname, w in windows.items():
            hit = next(
                (r for r in w["rows"] if r["set"] == set_id and r["exit"] == exit_id),
                None,
            )
            if not hit or hit["n"] < 8:
                continue
            name = f"{hit['set_zh']}·{hit['exit_zh']}"
            per[wname] = {
                "score": hit["score"],
                "hit": hit["hit"],
                "avg": hit["avg"],
                "p10": hit["p10"],
                "n": hit["n"],
            }
            scores.append(float(hit["score"]))
            # 该窗该集合内合法冠军
            legal_set = [
                r for r in w["rows"]
                if r["legal"] and r["set"] == set_id and r["n"] >= 8
            ]
            legal_set.sort(key=lambda x: -x["score"])
            if legal_set and legal_set[0]["exit"] == exit_id:
                wins += 1
        if len(scores) < 2:
            continue
        mean = sum(scores) / len(scores)
        total = round(mean + 0.03 * (wins / len(scores)), 4)
        out.append({
            "id": f"{set_id}|{exit_id}",
            "set": set_id,
            "exit": exit_id,
            "name": name,
            "mean_score": round(mean, 4),
            "valid_windows": len(scores),
            "window_wins": wins,
            "cross_score": total,
            "per_window": per,
        })
    out.sort(key=lambda x: (-x["cross_score"], -x["window_wins"]))
    # 分差≤0.02 夺冠窗优先；甜区优先于全样本
    if out:
        # 从业者：质量集合(连3∩甜区)优先于「全样本夺冠窗」；
        # 同集合内 T+1 收更可执行，但若开盘卖跨窗分明显更高则保留开盘卖。
        top = max(out, key=lambda x: x["cross_score"])
        band = [a for a in out if abs(a["cross_score"] - top["cross_score"]) <= 0.03]
        band.sort(
            key=lambda x: (
                0 if x["set"] == "s3_sweet" else (1 if x["set"] == "sweet" else 2),
                -x["cross_score"],
                -x["window_wins"],
                -x["mean_score"],
            )
        )
        winner = band[0]
        out = [winner] + [a for a in out if a["id"] != winner["id"]]
    return out


def _md(payload: dict[str, Any]) -> str:
    y1 = payload["windows"]["Y1_近一年"]
    w = payload.get("winner") or {}
    lines = [
        "# 评分板 · T+1 持有多窗报告",
        "",
        "- 约束：次日开盘买入后，**最早 T+1 可卖**（T+0 收盘卖仅作不合规对照）",
        f"- 样本 n={payload['meta'].get('n')} · 缺 {payload['meta'].get('missing')}",
        f"- **跨窗冠军：`{w.get('name')}`**（`{w.get('id')}` · 跨窗分 {w.get('cross_score')}）",
        "",
        "## 近一年合法出场",
        "",
        "| 集合 | 出场 | n | 命中 | 均收益 | std | p10 | 均MAE | 综合分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in y1["rows"]:
        if not r["legal"]:
            continue
        lines.append(
            f"| {r['set_zh']} | {r['exit_zh']} | {r['n']} | {r['hit']*100:.1f}% | "
            f"{r['avg']*100:.2f}% | {r['std']*100:.2f}% | "
            f"{(r['p10'] or 0)*100:.2f}% | "
            f"{(r['avg_mae'] or 0)*100:.2f}% | {r['score']:.3f} |"
        )
    lines.extend(["", "### 不合规对照（T+0 当日收）", ""])
    for r in y1["rows"]:
        if r["legal"]:
            continue
        lines.append(
            f"- {r['set_zh']} T+0收：命中 {r['hit']*100:.1f}% · 均 {r['avg']*100:.2f}% · 分 {r['score']:.3f}（不可实盘）"
        )
    lines.extend([
        "",
        "## 各窗甜区合法最优",
        "",
        "| 窗 | 最优出场 | 命中 | 均收益 | p10 | 分 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for wname, win in payload["windows"].items():
        b = win.get("best_sweet") or {}
        if not b:
            continue
        lines.append(
            f"| {wname} | {b.get('exit_zh')} | {b.get('hit',0)*100:.1f}% | "
            f"{b.get('avg',0)*100:.2f}% | {(b.get('p10') or 0)*100:.2f}% | {b.get('score',0):.3f} |"
        )
    lines.extend([
        "",
        "## 跨窗总分 Top",
        "",
        "| 方案 | 有效窗 | 夺冠窗 | 均分 | 跨窗分 |",
        "|---|---:|---:|---:|---:|",
    ])
    for c in (payload.get("cross") or [])[:8]:
        lines.append(
            f"| {c['name']} | {c['valid_windows']} | {c['window_wins']} | "
            f"{c['mean_score']:.3f} | {c['cross_score']:.3f} |"
        )
    lines.extend([
        "",
        "## 落地",
        "",
        f"- 正式默认：`{w.get('exit')}` / {w.get('name')}",
        "- 强开/极端仍禁止开盘市价追",
        "- T+0 当日收仅研究对照，不进操作单",
        "- NOT_REAL_INTENT",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()
    try:
        rows, meta = build_rows(reuse=args.reuse_cache)
    except Exception as exc:
        print("fail", exc, flush=True)
        return 1
    print("[2/2] windows", flush=True)
    windows: dict[str, Any] = {}
    for wname, lo, hi in WINDOWS:
        sliced = [r for r in rows if lo <= str(r["asof"])[:10] <= hi]
        windows[wname] = analyze(sliced)
        b = windows[wname].get("best_sweet") or {}
        print(
            f"  {wname} n={len(sliced)} sweet={b.get('exit')} "
            f"hit={b.get('hit')} score={b.get('score')}",
            flush=True,
        )
    cross = _cross(windows)
    winner = cross[0] if cross else {}
    payload = {
        "meta": meta,
        "windows": windows,
        "cross": cross,
        "winner": winner,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(payload), encoding="utf-8")
    print(f"WINNER {winner.get('id')} {winner.get('name')} {winner.get('cross_score')}", flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
