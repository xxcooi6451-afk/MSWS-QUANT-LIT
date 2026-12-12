#!/usr/bin/env python3
"""题材连续度主线 · 命中率提升变体网格 + 综合选优。

用法:
  python -u scripts/theme_hitrate_lift.py
  python -u scripts/theme_hitrate_lift.py --json outputs/theme_path_vote/theme_month_research_backtest_continuity_2m.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "theme_month_research_backtest",
    ROOT / "scripts" / "theme_month_research_backtest.py",
)
_bt = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_bt)
build_local_fund_persistence = _bt.build_local_fund_persistence
next_day_premium = _bt.next_day_premium
pick_daily_continuity = _bt.pick_daily_continuity

BASELINE_JSON = (
    ROOT
    / "outputs"
    / "theme_path_vote"
    / "theme_month_research_backtest_continuity_2m.json"
)
OUT_MD = ROOT / "outputs" / "theme_path_vote" / "hitrate_lift_2m.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "hitrate_lift_2m.json"


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    else:
        return x if x == x else None


def _join_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    picks = {f"{p.get('date')}|{_norm(p.get('leader_code'))}": p for p in (payload.get("picks") or [])}
    rows: list[dict[str, Any]] = []
    for prem in payload.get("premiums") or []:
        if prem.get("missing"):
            continue
        cp = _f(prem.get("close_premium"))
        if cp is None:
            continue
        key = f"{prem.get('asof')}|{_norm(prem.get('code'))}"
        pick = picks.get(key) or {}
        auction = prem.get("auction") or {}
        rows.append({
            "date": prem.get("asof") or pick.get("date"),
            "code": _norm(prem.get("code") or pick.get("leader_code")),
            "theme": pick.get("theme") or "",
            "tier": str(pick.get("tier") or ""),
            "rank": int(pick.get("rank") or 99),
            "streak": int(pick.get("streak") or 0),
            "persist_score": float(pick.get("persist_score") or 0.0),
            "fund_pos_streak": int(pick.get("fund_pos_streak") or 0),
            "one_day_tour": bool(pick.get("one_day_tour")),
            "fund_skip": bool(pick.get("fund_skip")),
            "net_inflow": _f(pick.get("net_inflow")),
            "open_premium": _f(prem.get("open_premium")),
            "close_premium": cp,
            "path_pnl": _f(prem.get("path_pnl")),
            "half_day_weak": bool(prem.get("half_day_weak")),
            "auction_ok": bool(auction.get("ok")),
            "auction_mode": str(auction.get("mode") or ""),
            "hold2_premium": _f(prem.get("hold2_premium")),
        })
    return rows


def _norm(code: Any) -> str:
    return "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]


@dataclass
class Variant:
    id: str
    name: str
    layer: str
    describe: str
    pred: Callable[[dict[str, Any]], bool]


def _variants() -> list[Variant]:
    def open_in(lo: float, hi: float) -> Callable[[dict[str, Any]], bool]:
        def _p(r: dict[str, Any]) -> bool:
            o = r.get("open_premium")
            return o is not None and lo <= float(o) <= hi

        return _p

    return [
        Variant("baseline", "基线·不过滤", "S0", "全部可计次日样本", lambda r: True),
        Variant(
            "S_streak3_p40",
            "选题·streak≥3+persist≥40",
            "S",
            "网格最优邻域：抬连续门槛",
            lambda r: r["streak"] >= 3 and r["persist_score"] >= 40,
        ),
        Variant(
            "S_streak3_p40_r5",
            "选题·streak≥3+persist≥40+rank≤5",
            "S",
            "再收紧名次",
            lambda r: r["streak"] >= 3 and r["persist_score"] >= 40 and r["rank"] <= 5,
        ),
        Variant(
            "S_tierAB",
            "选题·仅A/B档",
            "S",
            "剔除C档弱连续",
            lambda r: r["tier"] in {"A", "B"},
        ),
        Variant(
            "S_streak3_tierAB",
            "选题·streak≥3+A/B",
            "S",
            "连续×档位",
            lambda r: r["streak"] >= 3 and r["tier"] in {"A", "B"},
        ),
        Variant(
            "Q_no_tour",
            "质量·剔一日游",
            "Q",
            "one_day_tour=False",
            lambda r: not r["one_day_tour"],
        ),
        Variant(
            "Q_fund2",
            "质量·资金正连续≥2",
            "Q",
            "fund_pos_streak≥2 且非 fund_skip",
            lambda r: (not r["fund_skip"]) and r["fund_pos_streak"] >= 2,
        ),
        Variant(
            "E_open_m1_p3",
            "执行·开盘[-1%,+3%]",
            "E",
            "竞价/开盘甜区近似",
            open_in(-0.01, 0.03),
        ),
        Variant(
            "E_open_m1_p5",
            "执行·开盘[-1%,+5%]",
            "E",
            "略放宽上沿",
            open_in(-0.01, 0.05),
        ),
        Variant(
            "E_auction_sweet",
            "执行·竞价甜区",
            "E",
            "auction.mode=sweet 且 ok",
            lambda r: r["auction_ok"] and r["auction_mode"] == "sweet",
        ),
        Variant(
            "SE_best_combo",
            "组合·streak3+p40+开盘甜区",
            "SE",
            "选题最优邻域 × 开盘[-1,+3]",
            lambda r: (
                r["streak"] >= 3
                and r["persist_score"] >= 40
                and r.get("open_premium") is not None
                and -0.01 <= float(r["open_premium"]) <= 0.03
            ),
        ),
        Variant(
            "SEQ_full",
            "组合·streak3+p40+AB+剔一日游+开盘甜区",
            "SEQ",
            "全层叠加（样本会显著变少）",
            lambda r: (
                r["streak"] >= 3
                and r["persist_score"] >= 40
                and r["tier"] in {"A", "B"}
                and not r["one_day_tour"]
                and r.get("open_premium") is not None
                and -0.01 <= float(r["open_premium"]) <= 0.03
            ),
        ),
        Variant(
            "S_streak3_p40_r10_nofundskip",
            "选题·streak3+p40+资金未skip",
            "SQ",
            "网格冠军参数 + 资金质量",
            lambda r: (
                r["streak"] >= 3
                and r["persist_score"] >= 40
                and not r["fund_skip"]
            ),
        ),
        Variant(
            "E_skip_weak_open",
            "执行·剔弱开<-1%",
            "E",
            "只砍弱开，保留强势高开",
            lambda r: r.get("open_premium") is not None and float(r["open_premium"]) >= -0.01,
        ),
        Variant(
            "SE_streak3_skip_weak",
            "组合·streak3+p40+剔弱开",
            "SE",
            "抬连续且不砍真突破高开",
            lambda r: (
                r["streak"] >= 3
                and r["persist_score"] >= 40
                and r.get("open_premium") is not None
                and float(r["open_premium"]) >= -0.01
            ),
        ),
    ]


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    closes = [float(r["close_premium"]) for r in rows]
    paths = [float(r["path_pnl"]) for r in rows if r.get("path_pnl") is not None]
    n = len(closes)
    if n == 0:
        return {
            "n": 0, "hit_rate": 0.0, "avg": 0.0, "path_hit": 0.0,
            "path_avg": 0.0, "p10": None, "half_weak_share": 0.0,
        }
    hits = sum(1 for x in closes if x > 0) / n
    avg = sum(closes) / n
    path_hit = (sum(1 for x in paths if x > 0) / len(paths)) if paths else 0.0
    path_avg = (sum(paths) / len(paths)) if paths else 0.0
    ordered = sorted(closes)
    p10 = ordered[max(0, int(math.floor(0.1 * (n - 1))))]
    half = sum(1 for r in rows if r.get("half_day_weak")) / n
    return {
        "n": n,
        "hit_rate": round(hits, 4),
        "avg": round(avg, 6),
        "path_hit": round(path_hit, 4),
        "path_avg": round(path_avg, 6),
        "p10": round(p10, 6),
        "half_weak_share": round(half, 4),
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


def _split_halves(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dates = sorted({str(r["date"]) for r in rows})
    if len(dates) < 4:
        return rows, []
    mid = dates[len(dates) // 2]
    a = [r for r in rows if str(r["date"]) < mid]
    b = [r for r in rows if str(r["date"]) >= mid]
    return a, b


def eval_variants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base_st = _stats(rows)
    out: list[dict[str, Any]] = []
    for v in _variants():
        kept = [r for r in rows if v.pred(r)]
        st = _stats(kept)
        h1, h2 = _split_halves(kept)
        s1, s2 = _stats(h1), _stats(h2)
        robust = 0.0
        if s1["n"] >= 4 and s2["n"] >= 4:
            # 两半胜率都不比基线低超过 8pt
            if s1["hit_rate"] >= base_st["hit_rate"] - 0.08 and s2["hit_rate"] >= base_st["hit_rate"] - 0.08:
                robust = 0.05
            if s1["hit_rate"] >= base_st["hit_rate"] and s2["hit_rate"] >= base_st["hit_rate"]:
                robust = 0.08
        score = round(_composite(st) + robust, 4)
        out.append({
            "id": v.id,
            "name": v.name,
            "layer": v.layer,
            "describe": v.describe,
            "stats": st,
            "half1": s1,
            "half2": s2,
            "score": score,
            "delta_hit": round(st["hit_rate"] - base_st["hit_rate"], 4),
            "delta_avg": round(st["avg"] - base_st["avg"], 6),
        })
    out.sort(key=lambda x: (-x["score"], -x["stats"]["hit_rate"], -x["stats"]["n"]))
    return out


def rebuild_pick_grid(*, months: float = 2.0) -> list[dict[str, Any]]:
    """重选题网格（不依赖研究门控），验证 S 层参数。"""
    n = max(22, int(round(months * 22)))
    persist = build_local_fund_persistence(n=n, top_n=30)
    if not persist.get("ok"):
        return []
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    themes = persist.get("themes") or []
    next_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    prem_cache: dict[str, dict[str, Any]] = {}

    def row_of(p: dict[str, Any]) -> dict[str, Any] | None:
        nxt = next_map.get(p["date"])
        if not nxt or p.get("fund_skip"):
            return None
        key = f"{p['date']}|{_norm(p.get('leader_code'))}"
        if key not in prem_cache:
            try:
                prem_cache[key] = next_day_premium(p["leader_code"], p["date"], nxt)
            except Exception:
                prem_cache[key] = {"missing": True}
        prem = prem_cache[key]
        if prem.get("missing"):
            return None
        cp = _f(prem.get("close_premium"))
        if cp is None:
            return None
        return {
            "date": p["date"],
            "code": _norm(p["leader_code"]),
            "theme": p.get("theme"),
            "tier": str(p.get("tier") or ""),
            "rank": int(p.get("rank") or 99),
            "streak": int(p.get("streak") or 0),
            "persist_score": float(p.get("persist_score") or 0),
            "fund_pos_streak": int(p.get("fund_pos_streak") or 0),
            "one_day_tour": bool(p.get("one_day_tour")),
            "fund_skip": False,
            "open_premium": _f(prem.get("open_premium")),
            "close_premium": cp,
            "path_pnl": _f(prem.get("path_pnl")),
            "half_day_weak": bool(prem.get("half_day_weak")),
            "auction_ok": bool((prem.get("auction") or {}).get("ok")),
            "auction_mode": str((prem.get("auction") or {}).get("mode") or ""),
        }

    # 按 (rank, streak) 重新选题；溢价缓存避免重复读 K
    picked: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for max_rank in (5, 8, 10):
        for min_streak in (2, 3, 4):
            raw = pick_daily_continuity(
                themes, dates,
                min_present_streak=min_streak,
                max_rank=max_rank,
            )
            rows = [r for p in raw if (r := row_of(p))]
            picked[(max_rank, min_streak)] = rows
    print(f"  cached premiums={len(prem_cache)}")
    grid = []
    for (max_rank, min_streak), base_rows in picked.items():
        for min_persist in (35, 40, 45, 50):
            for tier_set in (None, ("A", "B")):
                rows = [
                    r for r in base_rows
                    if r["persist_score"] >= min_persist
                    and (tier_set is None or r["tier"] in tier_set)
                ]
                st = _stats(rows)
                sweet = [
                    r for r in rows
                    if r.get("open_premium") is not None
                    and -0.01 <= float(r["open_premium"]) <= 0.03
                ]
                st_s = _stats(sweet)
                label = (
                    f"rank≤{max_rank}/streak≥{min_streak}/persist≥{min_persist}"
                    + ("/AB" if tier_set else "")
                )
                grid.append({
                    "id": label,
                    "params": {
                        "max_rank": max_rank,
                        "min_streak": min_streak,
                        "min_persist": min_persist,
                        "tier_ab": bool(tier_set),
                    },
                    "stats": st,
                    "score": _composite(st),
                    "sweet_stats": st_s,
                    "sweet_score": _composite(st_s),
                })
    grid.sort(key=lambda x: (-x["score"], -x["stats"]["hit_rate"], -x["stats"]["n"]))
    return grid


def render_md(
    *,
    filter_results: list[dict[str, Any]],
    pick_grid: list[dict[str, Any]],
    baseline: dict[str, Any],
    winner_filter: dict[str, Any] | None,
    winner_pick: dict[str, Any] | None,
    overall: dict[str, Any],
) -> str:
    lines = [
        "# 题材命中率提升 · 验证报告",
        "",
        f"- 基线：n={baseline['n']} · 胜率 {baseline['hit_rate']*100:.1f}% · 均溢价 {baseline['avg']*100:.2f}%",
        f"- 过滤层冠军：`{winner_filter['id'] if winner_filter else '—'}`",
        f"- 重选题冠军：`{winner_pick['id'] if winner_pick else '—'}`",
        f"- **总体最优**：`{overall.get('id')}` · 综合分 {overall.get('score')} · "
        f"胜率 {overall.get('hit_rate', 0)*100:.1f}% · n={overall.get('n')} · "
        f"均溢价 {overall.get('avg', 0)*100:.2f}%",
        "",
        "## 过滤变体（基于既有 continuity 样本 join）",
        "",
        "| 变体 | 层 | n | 胜率 | Δ胜率 | 均溢价 | path胜率 | 综合分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in filter_results:
        st = r["stats"]
        lines.append(
            f"| {r['name']} | {r['layer']} | {st['n']} | {st['hit_rate']*100:.1f}% | "
            f"{r['delta_hit']*100:+.1f}pt | {st['avg']*100:.2f}% | "
            f"{st['path_hit']*100:.1f}% | {r['score']:.3f} |"
        )
    lines += [
        "",
        "## 重选题网格 Top10（本地资金 persistence 重建）",
        "",
        "| 参数 | n | 胜率 | 均溢价 | 综合分 | 甜区n | 甜区胜率 | 甜区分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in pick_grid[:10]:
        st, ss = r["stats"], r["sweet_stats"]
        lines.append(
            f"| {r['id']} | {st['n']} | {st['hit_rate']*100:.1f}% | {st['avg']*100:.2f}% | "
            f"{r['score']:.3f} | {ss['n']} | {ss['hit_rate']*100:.1f}% | {r['sweet_score']:.3f} |"
        )
    lines += [
        "",
        "## 结论",
        "",
        f"- 总体最优采用：**{overall.get('name') or overall.get('id')}**",
        f"- 推荐落地参数：`{json.dumps(overall.get('params') or overall.get('recommend'), ensure_ascii=False)}`",
        f"- 说明：{overall.get('note') or '—'}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(BASELINE_JSON))
    ap.add_argument("--skip-rebuild", action="store_true")
    ap.add_argument("--months", type=float, default=2.0)
    args = ap.parse_args()

    path = Path(args.json)
    if not path.is_file():
        print("missing json", path)
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = _join_rows(payload)
    print(f"[1/3] joined rows={len(rows)}")
    filter_results = eval_variants(rows)
    baseline = next(r for r in filter_results if r["id"] == "baseline")["stats"]
    winner_filter = next((r for r in filter_results if r["stats"]["n"] >= 8), filter_results[0])

    pick_grid: list[dict[str, Any]] = []
    if not args.skip_rebuild:
        print("[2/3] rebuild pick grid …")
        pick_grid = rebuild_pick_grid(months=args.months)
        print(f"  grid={len(pick_grid)}")
    else:
        print("[2/3] skip rebuild")

    winner_pick = None
    if pick_grid:
        # 决赛：裸选题 vs 选题+甜区，取综合分更高且 n≥8
        cands = []
        for g in pick_grid:
            if g["stats"]["n"] >= 8:
                cands.append({
                    "id": g["id"],
                    "name": f"重选题 {g['id']}",
                    "score": g["score"],
                    "hit_rate": g["stats"]["hit_rate"],
                    "avg": g["stats"]["avg"],
                    "n": g["stats"]["n"],
                    "path_hit": g["stats"]["path_hit"],
                    "params": {**g["params"], "open_filter": None},
                    "source": "pick_grid",
                })
            if g["sweet_stats"]["n"] >= 8:
                cands.append({
                    "id": g["id"] + "+open[-1,+3]",
                    "name": f"重选题+开盘甜区 {g['id']}",
                    "score": g["sweet_score"],
                    "hit_rate": g["sweet_stats"]["hit_rate"],
                    "avg": g["sweet_stats"]["avg"],
                    "n": g["sweet_stats"]["n"],
                    "path_hit": g["sweet_stats"]["path_hit"],
                    "params": {**g["params"], "open_filter": [-0.01, 0.03]},
                    "source": "pick_grid_sweet",
                })
        cands.sort(key=lambda x: (-x["score"], -x["hit_rate"], -x["n"]))
        winner_pick = cands[0] if cands else None

    filter_cand = {
        "id": winner_filter["id"],
        "name": winner_filter["name"],
        "score": winner_filter["score"],
        "hit_rate": winner_filter["stats"]["hit_rate"],
        "avg": winner_filter["stats"]["avg"],
        "n": winner_filter["stats"]["n"],
        "path_hit": winner_filter["stats"]["path_hit"],
        "params": {"filter_id": winner_filter["id"]},
        "source": "filter_variant",
        "recommend": {
            "pick": "continuity",
            "filter": winner_filter["id"],
            "describe": winner_filter["describe"],
        },
        "note": winner_filter["describe"],
    }

    pool = [filter_cand]
    if winner_pick:
        pool.append(winner_pick)
    pool.sort(key=lambda x: (-x["score"], -x["hit_rate"], -x["n"]))
    overall = pool[0]
    # 若过滤冠军与重选题接近，标注推荐参数统一成可落地的 continuity 参数
    if overall.get("source", "").startswith("pick_grid"):
        overall["recommend"] = {
            "pick": "continuity",
            **(overall.get("params") or {}),
        }
        overall["note"] = "重选题网格综合最优；可直接写入日更选题参数"
    elif winner_pick and winner_pick["score"] >= filter_cand["score"] - 0.02:
        overall = winner_pick
        overall["recommend"] = {"pick": "continuity", **(overall.get("params") or {})}
        overall["note"] = "重选题与过滤层接近，优先可落地的选题参数"

    print("[3/3] write report …")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    md = render_md(
        filter_results=filter_results,
        pick_grid=pick_grid,
        baseline=baseline,
        winner_filter=winner_filter,
        winner_pick=winner_pick,
        overall=overall,
    )
    OUT_MD.write_text(md, encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "baseline": baseline,
                "filter_results": filter_results,
                "pick_grid_top": pick_grid[:20],
                "winner_filter": winner_filter,
                "winner_pick": winner_pick,
                "overall": overall,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("DONE", OUT_MD)
    print(
        "OVERALL",
        overall.get("id"),
        f"score={overall.get('score')}",
        f"hit={overall.get('hit_rate')}",
        f"n={overall.get('n')}",
        f"avg={overall.get('avg')}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
