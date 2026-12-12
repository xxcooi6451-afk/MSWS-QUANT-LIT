"""涨停股 × 题材路径相似投票 → 当期最强题材。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant.analysis.theme_path_series import (
    BarsFn,
    default_bars_fn,
    path_similarity,
    stock_return_path,
    theme_return_path,
)

DEFAULT_CONFIG = {
    "window": 10,
    "min_days": 5,
    "method": "pearson",
    "mode": "score",
    "s_min": 0.35,
    "exclude_limit_days": True,
    "market_neutral": False,
    "market_code": "sh000001",
    "max_themes": 40,
    "max_members": 80,
    "max_gn_members": 400,
    "prefer_event_tree": True,
}


def load_config(path: str | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    config_path = Path(path) if path else None
    if config_path is not None and config_path.is_file():
        try:
            with config_path.open(encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                cfg.update({k: raw[k] for k in raw if k in cfg or k in (
                    "path_in_score", "path_weight", "prefer_event_tree",
                )})
        except Exception:
            pass
    return cfg


def stock_weight(sim: float, lbts: int, mode: str) -> float:
    mode = (mode or "score").lower()
    s = max(0.0, float(sim))
    if mode == "count":
        return 1.0
    if mode == "board":
        return s * (1.0 + 0.25 * max(0, int(lbts)))
    return s  # score


def assign_stock(
    stock_returns: list[float],
    theme_paths: dict[str, list[float]],
    *,
    method: str = "pearson",
    s_min: float = 0.35,
) -> dict[str, Any]:
    """单股对题材库选最大相似。"""
    best_t = None
    best_s = None
    scores: dict[str, float] = {}
    for name, tpath in theme_paths.items():
        # 对齐到最短
        n = min(len(stock_returns), len(tpath))
        if n < 2:
            continue
        sim = path_similarity(stock_returns[-n:], tpath[-n:], method=method)
        if sim is None:
            continue
        scores[name] = sim
        if best_s is None or sim > best_s:
            best_s = sim
            best_t = name
    if best_t is None or best_s is None or best_s < float(s_min):
        return {
            "theme": None,
            "sim": best_s,
            "scores": scores,
            "assigned": False,
        }
    return {
        "theme": best_t,
        "sim": best_s,
        "scores": scores,
        "assigned": True,
    }


def vote_themes(
    assignments: list[dict[str, Any]],
    *,
    mode: str = "score",
) -> dict[str, Any]:
    """assignments: [{code, theme, sim, lbts, assigned}]"""
    boxes: dict[str, dict[str, Any]] = {}
    for a in assignments:
        if not a.get("assigned") or not a.get("theme"):
            continue
        name = a["theme"]
        box = boxes.setdefault(
            name,
            {"theme": name, "votes": 0.0, "n_stocks": 0, "sims": [], "stocks": []},
        )
        w = stock_weight(float(a.get("sim") or 0), int(a.get("lbts") or 0), mode)
        box["votes"] += w
        box["n_stocks"] += 1
        box["sims"].append(float(a.get("sim") or 0))
        box["stocks"].append({
            "code": a.get("code"),
            "name": a.get("name") or "",
            "sim": round(float(a.get("sim") or 0), 4),
            "lbts": int(a.get("lbts") or 0),
            "weight": round(w, 4),
        })
    themes = []
    for box in boxes.values():
        sims = box["sims"]
        themes.append({
            "theme": box["theme"],
            "votes": round(box["votes"], 4),
            "n_stocks": box["n_stocks"],
            "avg_sim": round(sum(sims) / len(sims), 4) if sims else None,
            "stocks": sorted(box["stocks"], key=lambda x: (-x["sim"], x["code"])),
        })
    themes.sort(key=lambda x: (-x["votes"], -x["n_stocks"], x["theme"]))
    strongest = themes[0] if themes else None
    return {"themes": themes, "strongest": strongest}


def resolve_theme_universe(
    *,
    event_nodes: list[dict[str, Any]] | None = None,
    gn_concepts: list[dict[str, Any]] | None = None,
    prefer_event_tree: bool = True,
    max_themes: int = 40,
    max_gn_members: int = 400,
) -> list[dict[str, Any]]:
    """候选题材：[{theme, codes, source}]"""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(name: str, codes: list[str], source: str) -> None:
        name = str(name or "").strip()
        if not name or name in seen:
            return
        uniq = []
        u = set()
        for c in codes:
            d = "".join(ch for ch in str(c) if ch.isdigit())[-6:]
            if len(d) == 6 and d not in u:
                u.add(d)
                uniq.append(d)
        if len(uniq) < 2:
            return
        seen.add(name)
        out.append({"theme": name, "codes": uniq, "source": source, "n": len(uniq)})

    if prefer_event_tree:
        for n in event_nodes or []:
            lab = n.get("label") or n.get("theme") or ""
            codes = [s.get("code") for s in (n.get("stocks") or []) if s.get("code")]
            # 事件树节点成分可能很少：允许后续用 GN 补
            if codes:
                _add(str(lab), codes, "event_tree")
            if len(out) >= max_themes:
                return out[:max_themes]

    for c in gn_concepts or []:
        name = str(c.get("name") or "").strip()
        mc = int(c.get("member_count") or 0)
        if mc <= 0 or mc > max_gn_members:
            continue
        codes = c.get("codes") or c.get("members") or []
        if not codes and c.get("member_codes"):
            codes = c["member_codes"]
        _add(name, list(codes), "gn")
        if len(out) >= max_themes:
            break
    return out[:max_themes]


def run_path_vote(
    zt_stocks: list[dict[str, Any]],
    theme_universe: list[dict[str, Any]],
    *,
    end: str,
    config: dict[str, Any] | None = None,
    bars_fn: BarsFn | None = None,
    theme_paths_override: dict[str, list[float]] | None = None,
    stock_paths_override: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """主入口：涨停列表 + 题材宇宙 → 投票结果。

    可注入 theme_paths_override / stock_paths_override 做零 IO 单测。
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    window = int(cfg.get("window") or 10)
    min_days = int(cfg.get("min_days") or 5)
    method = str(cfg.get("method") or "pearson")
    mode = str(cfg.get("mode") or "score")
    s_min = float(cfg.get("s_min") or 0.35)
    exclude_limit = bool(cfg.get("exclude_limit_days", True))
    market_code = (
        str(cfg.get("market_code") or "sh000001")
        if cfg.get("market_neutral")
        else None
    )
    max_members = int(cfg.get("max_members") or 80)
    bars_fn = bars_fn or default_bars_fn()

    # 题材路径
    theme_paths: dict[str, list[float]] = dict(theme_paths_override or {})
    theme_meta: dict[str, dict] = {}
    if not theme_paths:
        for t in theme_universe:
            name = t["theme"]
            path = theme_return_path(
                t.get("codes") or [],
                end,
                window,
                bars_fn=bars_fn,
                market_code=market_code,
                exclude_limit_days=exclude_limit,
                max_members=max_members,
            )
            if path.get("n", 0) >= min_days:
                theme_paths[name] = path["returns"]
                theme_meta[name] = {
                    "n": path["n"],
                    "n_members_used": len(path.get("used_codes") or []),
                    "source": t.get("source"),
                }

    assignments = []
    skipped = []
    for s in zt_stocks:
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        lbts = int(s.get("lbts") or 0)
        name = s.get("name") or ""
        if stock_paths_override and code in stock_paths_override:
            rets = stock_paths_override[code]
            n = len(rets)
        else:
            sp = stock_return_path(
                code,
                end,
                window,
                bars_fn=bars_fn,
                market_code=market_code,
                exclude_limit_days=exclude_limit,
            )
            rets = sp.get("returns") or []
            n = int(sp.get("n") or 0)
        if n < min_days:
            skipped.append({"code": code, "name": name, "reason": "short_path", "n": n})
            continue
        if not theme_paths:
            skipped.append({"code": code, "name": name, "reason": "no_themes"})
            continue
        hit = assign_stock(rets, theme_paths, method=method, s_min=s_min)
        if not hit["assigned"]:
            skipped.append({
                "code": code,
                "name": name,
                "reason": "low_sim" if hit.get("sim") is not None else "no_match",
                "sim": hit.get("sim"),
            })
            continue
        assignments.append({
            "code": code,
            "name": name,
            "lbts": lbts,
            "theme": hit["theme"],
            "sim": hit["sim"],
            "assigned": True,
        })

    voted = vote_themes(assignments, mode=mode)
    degraded = (not theme_paths) or (not assignments and bool(zt_stocks))
    return {
        "ok": True,
        "degraded": degraded,
        "degraded_reason": (
            "无可用题材路径" if not theme_paths
            else ("无有效归属" if not assignments and zt_stocks else "")
        ),
        "window": window,
        "method": method,
        "mode": mode,
        "s_min": s_min,
        "zt_count": len(zt_stocks),
        "universe_size": len(theme_universe),
        "theme_paths_ready": len(theme_paths),
        "n_assigned": len(assignments),
        "assignments": assignments,
        "skipped": skipped,
        "themes": voted["themes"],
        "strongest": voted["strongest"],
        "theme_meta": theme_meta,
    }
