#!/usr/bin/env python3
"""主线批研评分板 · 命中率变体（收盘后可见信息）+ 综合选优。

评分板一天有多只确认主线。本脚本把「当日只留综合分最高的一只」扩成
全部 rank≤10 且连续≥2 的龙头，用真实题材分/剧本分重排，看哪种切片的
次日收盘命中率综合最好。

弱开过滤是开盘后才知道的执行层，单独成组，不拿来改夜间排序。

用法:
  python -u scripts/dailyboard_hitrate_lift.py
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

OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_hitrate_2m.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_hitrate_2m.json"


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
    """每个交易日全部确认主线（不只留最高的一只）。"""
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


def _with_premiums(
    rows: list[dict[str, Any]],
    dates: list[str],
) -> list[dict[str, Any]]:
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    nxt2 = {dates[i]: dates[i + 2] for i in range(len(dates) - 2)}
    cache: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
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
            continue
        scored = dict(row)
        _attach_scores(scored)
        scored["close_premium"] = float(prem["close_premium"])
        scored["open_premium"] = _f(prem.get("open_premium"))
        scored["path_pnl"] = _f(prem.get("path_pnl"))
        scored["half_day_weak"] = bool(prem.get("half_day_weak"))
        auction = prem.get("auction") or {}
        scored["auction_ok"] = bool(auction.get("ok"))
        out.append(scored)
    return out


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    closes = [float(r["close_premium"]) for r in rows]
    paths = [float(r["path_pnl"]) for r in rows if r.get("path_pnl") is not None]
    n = len(closes)
    if n == 0:
        return {"n": 0, "hit_rate": 0.0, "avg": 0.0, "path_hit": 0.0}
    return {
        "n": n,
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
    """现行规则：每日 persist → streak → rank → 资金，只留一只。"""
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


def _keep(
    rows: list[dict[str, Any]],
    pred: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    return [r for r in rows if pred(r)]


def evaluate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_rows = _current_best(rows)
    base_st = _stats(base_rows)
    specs: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        ("B0_current_best", "现行·每日一只（persist优先）", "B0", base_rows),
        ("B_all_qualified", "评分板·当日全部确认主线", "B", rows),
        ("B_top1_blend", "评分板·每日综合(题材=剧本)第一", "B", _topk(rows, "blend", 1)),
        ("B_top1_theme", "评分板·每日题材分第一", "B", _topk(rows, "theme_score", 1)),
        (
            "B_top1_theme_heavy",
            "评分板·每日题材偏重第一",
            "B",
            _topk(rows, "theme_heavy", 1),
        ),
        (
            "B_top1_playbook",
            "评分板·每日剧本分第一",
            "B",
            _topk(rows, "playbook_score", 1),
        ),
        (
            "B_top1_playbook_heavy",
            "评分板·每日剧本偏重第一",
            "B",
            _topk(rows, "playbook_heavy", 1),
        ),
        ("B_top3_blend", "评分板·每日综合前三", "B", _topk(rows, "blend", 3)),
        (
            "S_streak3",
            "选题·streak≥3 的确认主线",
            "S",
            _keep(rows, lambda r: int(r.get("streak") or 0) >= 3),
        ),
        (
            "S_persist40",
            "选题·persist≥40",
            "S",
            _keep(rows, lambda r: float(r.get("persist_score") or 0) >= 40),
        ),
        (
            "S_ab",
            "选题·仅 A/B 档",
            "S",
            _keep(rows, lambda r: str(r.get("tier") or "") in {"A", "B"}),
        ),
        (
            "S_rank5",
            "选题·rank≤5",
            "S",
            _keep(rows, lambda r: int(r.get("rank") or 99) <= 5),
        ),
        (
            "S_top1_blend_streak3",
            "选题·streak≥3 里每日综合第一",
            "S",
            _topk(rows, "blend", 1, lambda r: int(r.get("streak") or 0) >= 3),
        ),
        (
            "S_top1_theme_ab",
            "选题·A/B 里每日题材分第一",
            "S",
            _topk(
                rows,
                "theme_score",
                1,
                lambda r: str(r.get("tier") or "") in {"A", "B"},
            ),
        ),
        (
            "E_skip_weak_on_current",
            "执行对照·现行一只再剔弱开",
            "E",
            _keep(
                base_rows,
                lambda r: r.get("open_premium") is not None
                and float(r["open_premium"]) >= -0.01,
            ),
        ),
        (
            "E_skip_weak_on_all",
            "执行对照·全部确认主线再剔弱开",
            "E",
            _keep(
                rows,
                lambda r: r.get("open_premium") is not None
                and float(r["open_premium"]) >= -0.01,
            ),
        ),
    ]
    out: list[dict[str, Any]] = []
    for vid, name, layer, kept in specs:
        st = _stats(kept)
        score = _composite(st)
        out.append(
            {
                "id": vid,
                "name": name,
                "layer": layer,
                "stats": st,
                "score": score,
                "delta_hit": round(st["hit_rate"] - base_st["hit_rate"], 4),
                "delta_avg": round(st["avg"] - base_st["avg"], 6),
            }
        )
    out.sort(key=lambda x: (-x["score"], -x["stats"]["hit_rate"], -x["stats"]["n"]))
    return out, base_st


def _md(base: dict[str, Any], ranked: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# 主线批研评分板 · 命中率验证",
        "",
        f"- 窗：确认主线 {meta.get('n_rows')} 行 / {meta.get('n_days')} 日",
        f"- 现行基线（每日一只）：n={base['n']} · 胜率 {base['hit_rate']*100:.1f}% · 均溢价 {base['avg']*100:.2f}%",
        "",
        "| 变体 | 层 | n | 胜率 | Δ胜率 | 均溢价 | path胜率 | 综合分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranked:
        st = row["stats"]
        lines.append(
            f"| {row['name']} | {row['layer']} | {st['n']} | {st['hit_rate']*100:.1f}% "
            f"| {row['delta_hit']*100:+.1f}pt | {st['avg']*100:.2f}% | {st['path_hit']*100:.1f}% | {row['score']:.3f} |"
        )
    board = [r for r in ranked if r["layer"] in {"B0", "B", "S"} and r["stats"]["n"] >= 8]
    winner = board[0] if board else None
    lines.extend(["", "## 结论", ""])
    if winner:
        lines.append(
            f"- 夜间评分板可落地的最优：`{winner['id']}` · {winner['name']} · 综合分 {winner['score']:.3f}"
        )
    exec_best = next((r for r in ranked if r["layer"] == "E"), None)
    if exec_best:
        lines.append(
            f"- 开盘后执行对照最高：`{exec_best['id']}` · 综合分 {exec_best['score']:.3f}（不改夜间排序）"
        )
    lines.append("- NOT_REAL_INTENT")
    return "\n".join(lines) + "\n"


def main() -> int:
    n = max(22, int(round(2.0 * 22)))
    print(f"[1/3] persistence n={n}", flush=True)
    persist = _bt.build_local_fund_persistence(n=n, top_n=30)
    if not persist.get("ok"):
        print("persistence failed", persist.get("error"), flush=True)
        return 1
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    themes = persist.get("themes") or []
    print(f"  dates={len(dates)} themes={len(themes)}", flush=True)
    print("[2/3] qualify + next-day premium", flush=True)
    raw = collect_qualified(themes, dates)
    rows = _with_premiums(raw, dates)
    days = len({str(r["date"])[:10] for r in rows})
    print(f"  qualified_with_premium={len(rows)} days={days}", flush=True)
    print("[3/3] variants", flush=True)
    ranked, base = evaluate(rows)
    meta = {"n_rows": len(rows), "n_days": days, "dates": [dates[0], dates[-1]] if dates else []}
    payload = {"baseline": base, "ranked": ranked, "meta": meta}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(base, ranked, meta), encoding="utf-8")
    top = ranked[0]
    print(
        f"OVERALL {top['id']} score={top['score']} hit={top['stats']['hit_rate']} n={top['stats']['n']}",
        flush=True,
    )
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
