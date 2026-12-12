#!/usr/bin/env python3
"""评分板：分数/结构因子 → 次日正收益 多窗校准。

检验「分越高是否命中率越高」，并选出正收益应优先关注的因子。

用法:
  python -u scripts/dailyboard_score_hit_calibration.py
  python -u scripts/dailyboard_score_hit_calibration.py --reuse-cache
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "dailyboard_multiwindow_review",
    ROOT / "scripts" / "dailyboard_multiwindow_review.py",
)
_mw = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mw)

CACHE = ROOT / "outputs" / "theme_path_vote" / "dailyboard_calib_rows_1y.json"
OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_score_calibration.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_score_calibration.json"

ASOF_END = _mw.ASOF_END
WINDOWS = _mw.WINDOWS


def _hit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "hit_rate": 0.0, "avg": 0.0}
    hits = sum(1 for r in rows if float(r["close_premium"]) > 0)
    avg = sum(float(r["close_premium"]) for r in rows) / n
    return {"n": n, "hit_rate": round(hits / n, 4), "avg": round(avg, 6)}


def _quantile_buckets(
    rows: list[dict[str, Any]],
    key: str,
    *,
    n_bins: int = 4,
) -> list[tuple[str, list[dict[str, Any]]]]:
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get(key)))
        except (TypeError, ValueError):
            continue
    if len(vals) < n_bins * 3:
        return []
    ordered = sorted(vals)
    cuts = []
    for i in range(1, n_bins):
        idx = int(round(i * (len(ordered) - 1) / n_bins))
        cuts.append(ordered[idx])
    # unique cuts
    uniq: list[float] = []
    for c in cuts:
        if not uniq or c > uniq[-1]:
            uniq.append(c)
    if not uniq:
        return []

    def bucket_of(x: float) -> int:
        for i, c in enumerate(uniq):
            if x <= c:
                return i
        return len(uniq)

    bags: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(uniq) + 1)}
    for r in rows:
        try:
            x = float(r.get(key))
        except (TypeError, ValueError):
            continue
        bags[bucket_of(x)].append(r)
    labels = []
    edges = [-1e9] + uniq + [1e9]
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for i in range(len(bags)):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            lab = f"Q1(≤{hi:.1f})"
        elif i == len(bags) - 1:
            lab = f"Q{i+1}(>{lo:.1f})"
        else:
            lab = f"Q{i+1}({lo:.1f}~{hi:.1f})"
        out.append((lab, bags[i]))
        labels.append(lab)
    return out


def _cat_buckets(
    rows: list[dict[str, Any]],
    key: str,
    order: list[Any],
) -> list[tuple[str, list[dict[str, Any]]]]:
    bags: dict[str, list[dict[str, Any]]] = {str(k): [] for k in order}
    other: list[dict[str, Any]] = []
    for r in rows:
        v = r.get(key)
        sk = str(v)
        if sk in bags:
            bags[sk].append(r)
        else:
            other.append(r)
    out = [(str(k), bags[str(k)]) for k in order]
    if other:
        out.append(("other", other))
    return out


def _mono_score(bucket_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """高分桶相对低分桶是否更好；相邻上升比例。"""
    usable = [b for b in bucket_stats if int(b["n"]) >= 8]
    if len(usable) < 2:
        return {
            "mono_ratio": 0.0,
            "hi_lo_delta": 0.0,
            "hi_hit": 0.0,
            "lo_hit": 0.0,
            "usable_bins": len(usable),
            "score": 0.0,
        }
    ups = 0
    comps = 0
    for i in range(len(usable) - 1):
        comps += 1
        if usable[i + 1]["hit_rate"] >= usable[i]["hit_rate"] - 0.005:
            ups += 1
    mono = ups / comps if comps else 0.0
    lo, hi = usable[0], usable[-1]
    delta = float(hi["hit_rate"]) - float(lo["hit_rate"])
    # 综合：单调 40% + 高低差（夹到 ±30pt）40% + 高桶命中 20%
    delta_term = max(0.0, min(1.0, (delta + 0.05) / 0.30))
    score = 0.40 * mono + 0.40 * delta_term + 0.20 * float(hi["hit_rate"])
    if hi["n"] < 15 or lo["n"] < 15:
        score *= 0.75
    return {
        "mono_ratio": round(mono, 4),
        "hi_lo_delta": round(delta, 4),
        "hi_hit": float(hi["hit_rate"]),
        "lo_hit": float(lo["hit_rate"]),
        "usable_bins": len(usable),
        "score": round(score, 4),
    }


def _eval_factor(
    rows: list[dict[str, Any]],
    *,
    factor_id: str,
    name: str,
    layer: str,
    buckets: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    bucket_stats = []
    for lab, xs in buckets:
        st = _hit(xs)
        bucket_stats.append({"label": lab, **st})
    mono = _mono_score(bucket_stats)
    return {
        "id": factor_id,
        "name": name,
        "layer": layer,
        "buckets": bucket_stats,
        **mono,
    }


def analyze_window(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # streak categorical
    streak_rows = []
    for r in rows:
        s = int(r.get("streak") or 0)
        if s >= 4:
            tag = "≥4"
        elif s == 3:
            tag = "3"
        elif s == 2:
            tag = "2"
        else:
            tag = "≤1"
        rr = dict(r)
        rr["_streak_bucket"] = tag
        streak_rows.append(rr)

    open_rows = []
    for r in rows:
        o = r.get("open_premium")
        if o is None:
            continue
        o = float(o)
        if o < -0.01:
            tag = "弱开<-1%"
        elif o <= 0.04:
            tag = "甜区[-1,+4]"
        elif o <= 0.07:
            tag = "强开"
        else:
            tag = "极端>"
        rr = dict(r)
        rr["_open_bucket"] = tag
        open_rows.append(rr)

    factors = [
        _eval_factor(
            rows,
            factor_id="blend",
            name="题材/剧本等权 blend",
            layer="score",
            buckets=_quantile_buckets(rows, "blend"),
        ),
        _eval_factor(
            rows,
            factor_id="theme_score",
            name="题材分",
            layer="score",
            buckets=_quantile_buckets(rows, "theme_score"),
        ),
        _eval_factor(
            rows,
            factor_id="playbook_score",
            name="剧本分",
            layer="score",
            buckets=_quantile_buckets(rows, "playbook_score"),
        ),
        _eval_factor(
            streak_rows,
            factor_id="streak",
            name="连续天数 streak",
            layer="structure",
            buckets=_cat_buckets(streak_rows, "_streak_bucket", ["≤1", "2", "3", "≥4"]),
        ),
        _eval_factor(
            rows,
            factor_id="tier",
            name="连续度档位",
            layer="structure",
            buckets=_cat_buckets(rows, "tier", ["C", "B", "A"]),
        ),
        _eval_factor(
            rows,
            factor_id="persist_score",
            name="persist 分",
            layer="structure",
            buckets=_quantile_buckets(rows, "persist_score"),
        ),
        _eval_factor(
            rows,
            factor_id="tradeable_proxy",
            name="可交易代理",
            layer="structure",
            buckets=_cat_buckets(
                [{"_t": "可交易" if r.get("tradeable_proxy") else "观察", **r} for r in rows],
                "_t",
                ["观察", "可交易"],
            ),
        ),
        _eval_factor(
            open_rows,
            factor_id="open_band",
            name="次日开盘带（执行层）",
            layer="exec",
            buckets=_cat_buckets(open_rows, "_open_bucket", ["弱开<-1%", "甜区[-1,+4]", "强开", "极端>"]),
        ),
    ]
    # top1 daily by blend vs bottom — additional check
    by_day: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_day.setdefault(str(r["date"])[:10], []).append(r)
    top1, bot1 = [], []
    for xs in by_day.values():
        xs = sorted(xs, key=lambda r: -float(r.get("blend") or 0))
        if not xs:
            continue
        top1.append(xs[0])
        if len(xs) >= 2:
            bot1.append(xs[-1])
    factors.append(
        _eval_factor(
            top1 + bot1,
            factor_id="daily_blend_rank",
            name="同日 blend 第一 vs 末位",
            layer="rank",
            buckets=[("同日末位", bot1), ("同日第一", top1)],
        )
    )
    factors.sort(key=lambda x: (-float(x["score"]), -float(x["hi_lo_delta"])))
    return factors


def _cross(by_window: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    ids = {f["id"] for fs in by_window.values() for f in fs}
    meta = {}
    for fs in by_window.values():
        for f in fs:
            meta[f["id"]] = {"name": f["name"], "layer": f["layer"]}
    out = []
    for fid in ids:
        scores = []
        deltas = []
        wins = 0
        per = {}
        for w, fs in by_window.items():
            hit = next((f for f in fs if f["id"] == fid), None)
            if not hit:
                continue
            per[w] = {
                "score": hit["score"],
                "mono_ratio": hit["mono_ratio"],
                "hi_lo_delta": hit["hi_lo_delta"],
                "hi_hit": hit["hi_hit"],
                "lo_hit": hit["lo_hit"],
                "usable_bins": hit["usable_bins"],
            }
            if hit["usable_bins"] >= 2 and (hit["buckets"][-1]["n"] if hit["buckets"] else 0) >= 8:
                scores.append(float(hit["score"]))
                deltas.append(float(hit["hi_lo_delta"]))
                night_top = next((f for f in fs if f["layer"] != "exec"), None)
                # 窗内冠军：非 exec 最高分
                ranked = [f for f in fs if f["layer"] != "exec"]
                if ranked and ranked[0]["id"] == fid:
                    wins += 1
        mean = sum(scores) / len(scores) if scores else 0.0
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        valid = len(scores)
        win_rate = wins / valid if valid else 0.0
        # 执行层单独；夜间/结构争冠军
        if meta[fid]["layer"] == "exec":
            total = round(mean, 4)
            win_count = 0
        else:
            total = round(mean + 0.03 * win_rate + 0.05 * max(0.0, mean_delta), 4)
            win_count = wins
        out.append({
            "id": fid,
            "name": meta[fid]["name"],
            "layer": meta[fid]["layer"],
            "mean_score": round(mean, 4),
            "mean_hi_lo_delta": round(mean_delta, 4),
            "valid_windows": valid,
            "window_wins": win_count,
            "cross_score": total,
            "per_window": per,
        })
    non_exec = [a for a in out if a["layer"] != "exec" and a["valid_windows"] >= 2]
    non_exec.sort(key=lambda x: (-x["cross_score"], -x["window_wins"], -x["mean_hi_lo_delta"]))
    # 分差≤0.02 夺冠窗优先
    if non_exec:
        top = non_exec[0]
        band = [
            a for a in non_exec
            if abs(a["cross_score"] - top["cross_score"]) <= 0.02
        ]
        band.sort(
            key=lambda x: (
                -x["window_wins"],
                -x["mean_hi_lo_delta"],
                0 if x["id"] in {"streak", "daily_blend_rank", "blend"} else 1,
            )
        )
        winner = band[0]
        non_exec = [winner] + [a for a in non_exec if a["id"] != winner["id"]]
    execs = [a for a in out if a["layer"] == "exec"]
    execs.sort(key=lambda x: (-x["cross_score"], -x["mean_hi_lo_delta"]))
    return non_exec + execs


def _md(payload: dict[str, Any]) -> str:
    lines = [
        "# 评分板 · 分数→次日正收益 多窗校准报告",
        "",
        f"- 截止 `{ASOF_END}` · 样本行 {payload['meta'].get('n_rows')} · 缺溢价 {payload['meta'].get('missing')}",
        f"- **夜间/结构最优关注：`{payload.get('focus_winner')}`**",
        f"- 执行层最强信号：`{payload.get('exec_winner')}`（开盘后）",
        "",
        "## 结论先读",
        "",
    ]
    ans = payload.get("answer") or {}
    lines.append(f"- 分数越高是否更好？**{ans.get('score_higher_better_zh', '')}**")
    lines.append(f"- 想提高次日正收益概率，优先盯：{ans.get('watch_list_zh', '')}")
    lines.extend(["", "## 各窗：因子单调综合分 Top", ""])
    for w in payload.get("windows") or []:
        top = (w.get("factors") or [{}])[0]
        lines.append(
            f"- **{w['name']}**（n={w['n']}）：`{top.get('id')}` {top.get('name')} "
            f"· 高-低 Δhit={float(top.get('hi_lo_delta') or 0)*100:.1f}pt "
            f"· 高桶命中 {float(top.get('hi_hit') or 0)*100:.1f}%"
        )
    lines.extend([
        "",
        "## 跨窗因子排名",
        "",
        "| 因子 | 层 | 有效窗 | 夺冠窗 | 均Δhit | 跨窗分 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in payload.get("cross") or []:
        lines.append(
            f"| {row['name']} | {row['layer']} | {row['valid_windows']} | {row['window_wins']} | "
            f"{row['mean_hi_lo_delta']*100:+.1f}pt | {row['cross_score']:.3f} |"
        )
    # Y1 bucket detail for winner
    y1 = next((w for w in payload.get("windows") or [] if "一年" in w["name"]), None)
    if y1:
        lines.extend(["", f"## 近一年分桶明细（参考）", ""])
        for f in (y1.get("factors") or [])[:6]:
            lines.append(f"### {f['name']} (`{f['id']}`)")
            lines.append("")
            lines.append("| 桶 | n | 命中率 | 均溢价 |")
            lines.append("|---|---:|---:|---:|")
            for b in f.get("buckets") or []:
                lines.append(
                    f"| {b['label']} | {b['n']} | {b['hit_rate']*100:.1f}% | {b['avg']*100:.2f}% |"
                )
            lines.append("")
    lines.extend(["", "## 落地", ""])
    lines.append("- 政策：`dailyboard_hitrate_policy` 关注清单与校准结论同步")
    lines.append("- NOT_REAL_INTENT")
    return "\n".join(lines) + "\n"


def _answer(cross: list[dict[str, Any]], y1_factors: list[dict[str, Any]]) -> dict[str, Any]:
    blend = next((c for c in cross if c["id"] == "blend"), None)
    theme = next((c for c in cross if c["id"] == "theme_score"), None)
    rank = next((c for c in cross if c["id"] == "daily_blend_rank"), None)
    streak = next((c for c in cross if c["id"] == "streak"), None)
    open_b = next((c for c in cross if c["id"] == "open_band"), None)

    score_ok = False
    bits = []
    if blend and blend["mean_hi_lo_delta"] > 0.02:
        score_ok = True
        bits.append(f"blend 高桶较低桶 +{blend['mean_hi_lo_delta']*100:.1f}pt")
    if theme and theme["mean_hi_lo_delta"] > 0.02:
        score_ok = True
        bits.append(f"题材分 +{theme['mean_hi_lo_delta']*100:.1f}pt")
    if rank and rank["mean_hi_lo_delta"] > 0.02:
        score_ok = True
        bits.append(f"同日blend第一 vs 末位 +{rank['mean_hi_lo_delta']*100:.1f}pt")
    if not score_ok:
        zh = "不完全成立：绝对分桶单调偏弱，更多靠结构闸与相对排序"
    else:
        zh = "大体成立（" + "；".join(bits) + "），但结构因子往往更稳"

    watch = []
    for c in cross:
        if c["layer"] == "exec":
            continue
        if c["mean_hi_lo_delta"] <= 0 and c["id"] not in {"streak", "daily_blend_rank", "blend"}:
            continue
        watch.append(c)
        if len(watch) >= 3:
            break
    # force include streak / open if strong
    watch_ids = [w["id"] for w in watch]
    if streak and streak["id"] not in watch_ids and streak["mean_hi_lo_delta"] > 0:
        watch.append(streak)
    watch_zh = "、".join(f"{w['name']}(`{w['id']}`)" for w in watch[:4])
    if open_b and open_b["mean_hi_lo_delta"] > 0.05:
        watch_zh += f"；开盘后避开弱开（`open_band` Δ{open_b['mean_hi_lo_delta']*100:+.1f}pt）"
    return {
        "score_higher_better_zh": zh,
        "watch_list_zh": watch_zh or "streak≥3 + 同日blend靠前 + 开盘甜区",
        "focus_ids": [w["id"] for w in watch[:4]],
    }


def load_or_build_rows(*, reuse: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if reuse and CACHE.is_file():
        payload = json.loads(CACHE.read_text(encoding="utf-8"))
        rows = payload.get("rows") or []
        meta = payload.get("meta") or {}
        if rows:
            print(f"reuse cache n={len(rows)}", flush=True)
            return rows, meta
    n = 280
    print(f"[1/3] persistence n={n}", flush=True)
    persist = _mw._bt.build_local_fund_persistence(n=n, top_n=30, end=ASOF_END)
    if not persist.get("ok"):
        raise RuntimeError(persist.get("error") or "persistence failed")
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    themes = persist.get("themes") or []
    print(f"  {dates[0]}→{dates[-1]} themes={len(themes)}", flush=True)
    print("[2/3] qualify + premiums", flush=True)
    raw = _mw.collect_qualified(themes, dates)
    rows, missing, cache_n = _mw._with_premiums(raw, dates)
    meta = {
        "date_first": dates[0],
        "date_last": dates[-1],
        "n_rows": len(rows),
        "missing": missing,
        "qualified_raw": len(raw),
        "cache_n": cache_n,
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    # slim rows for cache
    slim = []
    keep = {
        "date", "leader_code", "theme", "streak", "rank", "persist_score", "tier",
        "blend", "theme_score", "playbook_score", "tradeable_proxy",
        "close_premium", "open_premium", "path_pnl", "fund_skip", "one_day_tour",
    }
    for r in rows:
        slim.append({k: r.get(k) for k in keep})
    CACHE.write_text(
        json.dumps({"meta": meta, "rows": slim}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  cached {CACHE}", flush=True)
    return rows, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()
    try:
        rows, meta = load_or_build_rows(reuse=args.reuse_cache)
    except Exception as exc:
        print("build failed", exc, flush=True)
        return 1
    print("[3/3] calibrate windows", flush=True)
    by_window: dict[str, list[dict[str, Any]]] = {}
    window_payloads = []
    for wname, lo, hi in WINDOWS:
        sliced = [r for r in rows if lo <= str(r["date"])[:10] <= hi]
        factors = analyze_window(sliced)
        by_window[wname] = factors
        window_payloads.append({
            "name": wname,
            "lo": lo,
            "hi": hi,
            "n": len(sliced),
            "factors": factors,
        })
        top = factors[0] if factors else {}
        print(
            f"  {wname} n={len(sliced)} top={top.get('id')} "
            f"Δ={top.get('hi_lo_delta')} hi_hit={top.get('hi_hit')}",
            flush=True,
        )
    cross = _cross(by_window)
    focus_winner = next((c["id"] for c in cross if c["layer"] != "exec"), None)
    exec_winner = next((c["id"] for c in cross if c["layer"] == "exec"), None)
    y1 = next((w for w in window_payloads if "一年" in w["name"]), window_payloads[-1])
    answer = _answer(cross, y1.get("factors") or [])
    payload = {
        "meta": meta,
        "windows": window_payloads,
        "cross": cross,
        "focus_winner": focus_winner,
        "exec_winner": exec_winner,
        "answer": answer,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(payload), encoding="utf-8")
    print(f"FOCUS {focus_winner} EXEC {exec_winner}", flush=True)
    print(answer.get("score_higher_better_zh"), flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
