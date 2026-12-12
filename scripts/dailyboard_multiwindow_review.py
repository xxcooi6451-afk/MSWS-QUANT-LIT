#!/usr/bin/env python3
"""主线批研评分板 · 多窗复核（1-3/4-6/7-9/10至今/1年）+ 跨窗选优。

用法:
  python -u scripts/dailyboard_multiwindow_review.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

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

from quant.analysis.research_daily import _playbook_score, _theme_score

OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_multiwindow_review.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_multiwindow_review.json"

ASOF_END = "2026-12-07"
WINDOWS: list[tuple[str, str, str]] = [
    ("Q1_1-3月", "2026-01-01", "2026-03-31"),
    ("Q2_4-6月", "2026-04-01", "2026-06-30"),
    ("Q3_7-9月", "2026-07-01", "2026-09-30"),
    ("Q4_10月至今", "2026-10-01", ASOF_END),
    ("Y1_近一年", "2025-12-08", ASOF_END),
]


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    else:
        return x if x == x else None


def collect_qualified(
    themes: list[dict[str, Any]],
    dates: list[str],
    *,
    min_present_streak: int = 2,
    max_rank: int = 10,
    top_n: int = 30,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    min_p = max(2, int(min_present_streak))
    rank_cap = max(3, int(max_rank))
    for i, d in enumerate(dates):
        for t in themes:
            present = t.get("present_hist") or []
            ranks = t.get("rank_hist") or []
            hist = t.get("net_inflow_hist") or []
            if i >= len(present) or not present[i]:
                continue
            code, _name = _bt._leader_of(t, asof_index=i)
            if not code:
                continue
            rank_i = None
            if i < len(ranks) and ranks[i] is not None:
                try:
                    rank_i = int(ranks[i])
                except (TypeError, ValueError):
                    rank_i = None
            if rank_i is None or rank_i <= 0 or rank_i > rank_cap:
                continue
            ps = _bt._trailing_true_streak(present, i)
            if ps < min_p:
                continue
            metrics = _bt._asof_persist_slice(t, i, top_n=top_n)
            pscore = float(metrics.get("persist_score") or 0.0)
            cont = float(metrics.get("continuity") or 0.0)
            ms = int(_bt._max_streak_hist(present[: i + 1]) or ps)
            fps = _bt._trailing_pos_streak(hist, i) if i < len(hist) else 0
            net = float(hist[i]) if i < len(hist) and hist[i] is not None else 0.0
            row = _bt._pick_row(
                t,
                date=d,
                net=net,
                fund_pos_streak=fps,
                present_streak=ps,
                score=pscore,
                asof_index=i,
                rank=rank_i,
                persist_score_asof=pscore,
                continuity_asof=cont,
                max_streak_asof=ms,
            )
            align = _bt.fund_soft_align(
                row.get("net_inflow"),
                net_inflow_hist=hist,
                asof_index=i,
            )
            tier = _bt.continuity_tier(
                rank=row.get("rank"),
                streak=row.get("streak"),
                persist_score=row.get("persist_score"),
            )
            row["fund_align"] = align
            row["tier"] = tier["tier"]
            row["tier_size_mult"] = tier["size_mult"]
            row["fund_skip"] = bool(align.get("skip"))
            rows.append(row)
    return rows


def _attach_scores(row: dict[str, Any]) -> None:
    theme = _theme_score(
        {
            "streak": row.get("streak"),
            "persist_score": row.get("persist_score"),
            "fund_score": row.get("fund_score") or 0,
            "one_day_tour": row.get("one_day_tour"),
        }
    )
    fa = row.get("fund_align") or {}
    elig_ok = not row.get("fund_skip") and not row.get("one_day_tour")
    try:
        size = float(row.get("tier_size_mult") or 0) * float(fa.get("size_mult") or 1)
    except (TypeError, ValueError):
        size = 0.0
    tradeable = elig_ok and size > 0
    tier = str(row.get("tier") or "")
    action = "enter" if tradeable and tier in {"A", "B"} else "watch"
    playbook = _playbook_score(
        {
            "tradeable": tradeable,
            "size_mult": size,
            "strategy_action": action,
            "eligibility": {"ok": elig_ok},
        }
    )
    row["theme_score"] = theme
    row["playbook_score"] = playbook
    row["blend"] = round(0.5 * theme + 0.5 * playbook, 4)
    row["theme_heavy"] = round(0.7 * theme + 0.3 * playbook, 4)
    row["playbook_heavy"] = round(0.3 * theme + 0.7 * playbook, 4)
    row["tradeable_proxy"] = tradeable


def _with_premiums(
    rows: list[dict[str, Any]],
    dates: list[str],
) -> list[dict[str, Any]]:
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    nxt2 = {dates[i]: dates[i + 2] for i in range(len(dates) - 2)}
    cache: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    missing = 0
    for row in rows:
        d = str(row["date"])[:10]
        n = nxt.get(d)
        if not n:
            continue
        code = str(row.get("leader_code") or "")
        key = f"{d}|{code}"
        if key not in cache:
            cache[key] = _bt.next_day_premium(code, d, n, nxt2=nxt2.get(d))
        prem = _bt.enrich_path_and_exec(row, cache[key])
        if prem.get("missing") or _f(prem.get("close_premium")) is None:
            missing += 1
            continue
        scored = dict(row)
        _attach_scores(scored)
        scored["close_premium"] = float(prem["close_premium"])
        scored["open_premium"] = _f(prem.get("open_premium"))
        scored["path_pnl"] = _f(prem.get("path_pnl"))
        scored["half_day_weak"] = bool(prem.get("half_day_weak"))
        out.append(scored)
    return out, missing, len(cache)


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    closes = [float(r["close_premium"]) for r in rows]
    paths = [float(r["path_pnl"]) for r in rows if r.get("path_pnl") is not None]
    n = len(closes)
    if n == 0:
        return {"n": 0, "hit_rate": 0.0, "avg": 0.0, "path_hit": 0.0, "days": 0}
    return {
        "n": n,
        "days": len({str(r["date"])[:10] for r in rows}),
        "hit_rate": round(sum(1 for x in closes if x > 0) / n, 4),
        "avg": round(sum(closes) / n, 6),
        "path_hit": round(
            (sum(1 for x in paths if x > 0) / len(paths)) if paths else 0.0, 4
        ),
    }


def _composite(st: dict[str, Any]) -> float:
    n = int(st.get("n") or 0)
    hit = float(st.get("hit_rate") or 0)
    avg = float(st.get("avg") or 0)
    path_hit = float(st.get("path_hit") or 0)
    avg_term = max(0.0, min(1.0, avg / 0.05))
    n_term = min(n / 15.0, 1.0)
    score = 0.40 * hit + 0.25 * avg_term + 0.20 * n_term + 0.15 * path_hit
    if n < 8:
        score *= 0.5
    if n < 5:
        score *= 0.5
    return round(score, 4)


def _current_best(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r["date"])[:10], []).append(r)
    out: list[dict[str, Any]] = []
    for xs in grouped.values():
        xs.sort(
            key=lambda r: (
                -float(r.get("persist_score") or 0),
                -int(r.get("streak") or 0),
                int(r.get("rank") or 99),
                -int(r.get("fund_pos_streak") or 0),
                -float(r.get("net_inflow") or 0),
            )
        )
        out.append(xs[0])
    return out


def _topk(
    rows: list[dict[str, Any]],
    key: str,
    k: int,
    pred: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if pred is not None and not pred(r):
            continue
        grouped.setdefault(str(r["date"])[:10], []).append(r)
    out: list[dict[str, Any]] = []
    for xs in grouped.values():
        xs.sort(key=lambda r: -float(r.get(key) or 0))
        out.extend(xs[:k])
    return out


def _keep(rows: list[dict[str, Any]], pred: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    return [r for r in rows if pred(r)]


def evaluate_window(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_rows = _current_best(rows)
    base_st = _stats(base_rows)
    specs: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        ("B0_current_best", "现行·每日一只", "B0", base_rows),
        ("B_top1_blend", "每日blend第一", "B", _topk(rows, "blend", 1)),
        ("B_top1_theme", "每日题材分第一", "B", _topk(rows, "theme_score", 1)),
        ("B_top1_theme_heavy", "每日题材偏重第一", "B", _topk(rows, "theme_heavy", 1)),
        ("S_top1_blend_streak3", "streak≥3·每日blend第一", "S", _topk(rows, "blend", 1, lambda r: int(r.get("streak") or 0) >= 3)),
        ("S_top1_blend_streak2", "streak≥2·每日blend第一", "S", _topk(rows, "blend", 1, lambda r: int(r.get("streak") or 0) >= 2)),
        ("S_top1_theme_streak3", "streak≥3·每日题材第一", "S", _topk(rows, "theme_score", 1, lambda r: int(r.get("streak") or 0) >= 3)),
        ("S_top1_blend_ab", "A/B·每日blend第一", "S", _topk(rows, "blend", 1, lambda r: str(r.get("tier") or "") in {"A", "B"})),
        ("S_top1_tradeable_blend", "可交易代理·每日blend第一", "S", _topk(rows, "blend", 1, lambda r: bool(r.get("tradeable_proxy")))),
        ("S_top1_blend_streak3_tradeable", "streak≥3且可交易·blend第一", "S", _topk(rows, "blend", 1, lambda r: int(r.get("streak") or 0) >= 3 and bool(r.get("tradeable_proxy")))),
        ("E_skip_weak_current", "执行对照·现行一只剔弱开", "E", _keep(base_rows, lambda r: r.get("open_premium") is not None and float(r["open_premium"]) >= -0.01)),
        ("E_skip_weak_streak3_blend", "执行对照·streak3 blend再剔弱开", "E", _keep(_topk(rows, "blend", 1, lambda r: int(r.get("streak") or 0) >= 3), lambda r: r.get("open_premium") is not None and float(r["open_premium"]) >= -0.01)),
    ]
    out: list[dict[str, Any]] = []
    for vid, name, layer, kept in specs:
        st = _stats(kept)
        score = _composite(st)
        out.append({
            "id": vid,
            "name": name,
            "layer": layer,
            "stats": st,
            "score": score,
            "delta_hit": round(st["hit_rate"] - base_st["hit_rate"], 4),
        })
    out.sort(key=lambda x: (-x["score"], -x["stats"]["hit_rate"], -x["stats"]["n"]))
    return out, base_st


def _slice(rows: list[dict[str, Any]], lo: str, hi: str) -> list[dict[str, Any]]:
    return [r for r in rows if lo <= str(r["date"])[:10] <= hi]


def _cross_window_rank(by_window: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """跨窗总分：有效窗均分 + 夺冠稳健。"""
    ids: set[str] = set()
    meta: dict[str, dict[str, Any]] = {}
    for ranked in by_window.values():
        for row in ranked:
            ids.add(row["id"])
            meta[row["id"]] = {"name": row["name"], "layer": row["layer"]}
    agg: list[dict[str, Any]] = []
    for vid in ids:
        wins = 0
        per: dict[str, Any] = {}
        for wname, ranked in by_window.items():
            hit = next((r for r in ranked if r["id"] == vid), None)
            if not hit:
                continue
            n = int(hit["stats"]["n"])
            per[wname] = {
                "score": hit["score"],
                "n": n,
                "hit_rate": hit["stats"]["hit_rate"],
                "avg": hit["stats"]["avg"],
                "path_hit": hit["stats"]["path_hit"],
            }
            night_top = next((r for r in ranked if r["layer"] != "E"), None)
            if (
                meta[vid]["layer"] != "E"
                and n >= 8
                and night_top
                and night_top["id"] == vid
            ):
                wins += 1
        valid_scores = [
            float(v["score"]) for v in per.values() if int(v["n"]) >= 8
        ]
        mean = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
        valid = len(valid_scores)
        if meta[vid]["layer"] == "E":
            total = round(mean, 4)
            win_count = 0
        else:
            win_rate = wins / valid if valid else 0.0
            total = round(mean + 0.03 * win_rate, 4)
            win_count = wins
        agg.append({
            "id": vid,
            "name": meta[vid]["name"],
            "layer": meta[vid]["layer"],
            "mean_score": round(mean, 4) if valid_scores else 0.0,
            "valid_windows": valid,
            "window_wins": win_count,
            "cross_score": total,
            "per_window": per,
        })
    night = [a for a in agg if a["layer"] != "E" and a["valid_windows"] >= 2]
    night.sort(key=lambda x: (-x["cross_score"], -x["window_wins"], -x["valid_windows"]))
    # 从业者裁决：跨窗分差 ≤0.02 时，夺冠窗更多优先（防 Q4 小样本抬均值）
    if night:
        top = night[0]
        band = [
            a for a in night
            if abs(float(a["cross_score"]) - float(top["cross_score"])) <= 0.02
        ]
        band.sort(
            key=lambda x: (
                -int(x["window_wins"]),
                -float(x["mean_score"]),
                0 if x["id"] == "S_top1_blend_streak3" else 1,
            )
        )
        winner = band[0]
        night = [winner] + [a for a in night if a["id"] != winner["id"]]
    execs = [a for a in agg if a["layer"] == "E"]
    execs.sort(key=lambda x: (-x["cross_score"], -x["valid_windows"]))
    return night + execs


def _md(payload: dict[str, Any]) -> str:
    lines = [
        "# 主线批研评分板 · 多窗复核报告",
        "",
        f"- 截止日：`{ASOF_END}` · 确认主线行 {payload['meta'].get('n_rows')} · 缺溢价 {payload['meta'].get('missing_premium')}",
        f"- 数据窗：{payload['meta'].get('date_first')} → {payload['meta'].get('date_last')}",
        f"- **跨窗夜间冠军：`{payload.get('night_winner')}`**",
        f"- 执行对照最高：`{payload.get('exec_best')}`（不改夜间排序）",
        "",
        "## 各窗基线与冠军",
        "",
        "| 窗 | 基线n | 基线胜率 | 基线均溢价 | 窗内冠军 | 冠军胜率 | 冠军综合分 |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for w in payload.get("windows") or []:
        b = w["baseline"]
        top = (w["ranked"] or [{}])[0]
        # 窗内冠军取非 E
        night = next((r for r in w["ranked"] if r["layer"] != "E"), top)
        lines.append(
            f"| {w['name']} | {b['n']} | {b['hit_rate']*100:.1f}% | {b['avg']*100:.2f}% | "
            f"{night.get('name','')} | {night['stats']['hit_rate']*100:.1f}% | {night['score']:.3f} |"
        )
    lines.extend(["", "## 跨窗总分（夜间层）", "", "| 变体 | 层 | 有效窗 | 夺冠窗 | 均分 | 跨窗分 |", "|---|---|---:|---:|---:|---:|"])
    for row in payload.get("cross") or []:
        if row["layer"] == "E":
            continue
        lines.append(
            f"| {row['name']} | {row['layer']} | {row['valid_windows']} | {row['window_wins']} | "
            f"{row['mean_score']:.3f} | {row['cross_score']:.3f} |"
        )
    lines.extend(["", "## 执行对照（跨窗）", ""])
    for row in payload.get("cross") or []:
        if row["layer"] != "E":
            continue
        lines.append(f"- `{row['id']}` {row['name']} · 跨窗分 {row['cross_score']:.3f}")
    lines.extend(["", "## 结论", ""])
    lines.append(f"- 落地夜间策略：`{payload.get('night_winner')}`")
    lines.append("- 排序仍叠加可交易优先（排布审计 layout_v2）")
    lines.append("- NOT_REAL_INTENT")
    return "\n".join(lines) + "\n"


def main() -> int:
    # ~1Y trading days + buffer before Y1 start for streak context
    n = 280
    print(f"[1/4] persistence n={n} end={ASOF_END}", flush=True)
    persist = _bt.build_local_fund_persistence(n=n, top_n=30, end=ASOF_END)
    if not persist.get("ok"):
        print("persistence failed", persist.get("error"), flush=True)
        return 1
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    themes = persist.get("themes") or []
    print(f"  dates={len(dates)} {dates[0]}→{dates[-1]} themes={len(themes)}", flush=True)

    print("[2/4] qualify", flush=True)
    raw = collect_qualified(themes, dates)
    print(f"  qualified={len(raw)}", flush=True)

    print("[3/4] next-day premiums (slow)", flush=True)
    rows, missing, cache_n = _with_premiums(raw, dates)
    print(f"  with_premium={len(rows)} missing={missing} cache={cache_n}", flush=True)

    print("[4/4] windows", flush=True)
    by_window: dict[str, list[dict[str, Any]]] = {}
    window_payloads: list[dict[str, Any]] = []
    for wname, lo, hi in WINDOWS:
        sliced = _slice(rows, lo, hi)
        ranked, base = evaluate_window(sliced)
        by_window[wname] = ranked
        window_payloads.append({
            "name": wname,
            "lo": lo,
            "hi": hi,
            "baseline": base,
            "ranked": ranked,
            "n_rows": len(sliced),
            "n_days": len({str(r["date"])[:10] for r in sliced}),
        })
        top = next((r for r in ranked if r["layer"] != "E"), ranked[0] if ranked else {})
        print(
            f"  {wname}: rows={len(sliced)} base_hit={base['hit_rate']:.3f} "
            f"winner={top.get('id')} score={top.get('score')}",
            flush=True,
        )

    cross = _cross_window_rank(by_window)
    night_winner = next((c["id"] for c in cross if c["layer"] != "E"), None)
    exec_best = next((c["id"] for c in cross if c["layer"] == "E"), None)
    payload = {
        "meta": {
            "asof_end": ASOF_END,
            "date_first": dates[0] if dates else None,
            "date_last": dates[-1] if dates else None,
            "n_rows": len(rows),
            "missing_premium": missing,
            "qualified_raw": len(raw),
        },
        "windows": window_payloads,
        "cross": cross,
        "night_winner": night_winner,
        "exec_best": exec_best,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(payload), encoding="utf-8")
    print(f"NIGHT_WINNER {night_winner}", flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
