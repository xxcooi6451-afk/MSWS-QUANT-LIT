#!/usr/bin/env python3
"""主线批研评分板 · 排布/参数/真实性/可靠性审计。

对已落盘的 outputs/research_daily/YYYYMMDD.json 做：
1. 六维与综合分可复算（真实性）
2. asof vs 天梯、深报覆盖、轨就绪度（可靠性）
3. 排布可解释性：顶部是否被 veto/弱连续挤占
4. 参数对照：现行综合分排序 vs hitrate 闸排序 vs 可交易优先

用法:
  python -u scripts/dailyboard_board_audit.py
  python -u scripts/dailyboard_board_audit.py --asof 2026-12-07
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.dailyboard_hitrate_policy import blend_score, sort_board_rows
from quant.analysis.research_daily import (
    DIM_WEIGHTS,
    ladder_asof_ymd,
    load_daily_board,
    score_report,
    store_path,
)

OUT_MD = ROOT / "outputs" / "theme_path_vote" / "dailyboard_board_audit.md"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "dailyboard_board_audit.json"


def _recompute_row(row: dict[str, Any]) -> dict[str, Any]:
    """用板上可见字段尽量复算；缺 tracks 时用已存 dimensions 回灌。"""
    dims = dict(row.get("dimensions") or {})
    payload = {
        "tracks": {
            "price": {"stance": "neutral", "confidence": 0.0},
            "fundamentals": {"stance": "neutral", "confidence": 0.0},
            "event": {"stance": "neutral", "confidence": 0.0},
            "macro": {"stance": "neutral", "confidence": 0.0},
        },
        "tradeable": row.get("tradeable"),
        "size_mult": row.get("size_mult"),
        "strategy_action": row.get("strategy_action"),
        "eligibility": {"ok": True},
        "strategy_playbook": {},
    }
    # 用已存维分反推：真实性以「综合分 = 权重点积」为主，
    # theme/playbook 用公式重算后与存盘比。
    scored_theme = score_report(
        {
            **payload,
            "tradeable": row.get("tradeable"),
            "size_mult": row.get("size_mult"),
            "strategy_action": row.get("strategy_action"),
            "eligibility": {"ok": row.get("tradeable") or True},
        },
        theme_ctx=row.get("theme_ctx") or {},
    )
    # 综合分按存盘六维 * 现行权重复算（不依赖 tracks）
    wsum = sum(DIM_WEIGHTS.values())
    composite = 0.0
    for k, w in DIM_WEIGHTS.items():
        composite += float(dims.get(k) or 0.0) * w
    composite = round(composite / wsum, 1) if wsum else 0.0
    return {
        "stored_composite": row.get("composite"),
        "recomputed_composite": composite,
        "composite_match": abs(float(row.get("composite") or 0) - composite) < 0.15,
        "theme_stored": dims.get("theme"),
        "theme_recomputed": scored_theme["dimensions"]["theme"],
        "playbook_stored": dims.get("playbook"),
        "playbook_recomputed": scored_theme["dimensions"]["playbook"],
    }


def _layout_metrics(items: list[dict[str, Any]], top_n: int = 5) -> dict[str, Any]:
    top = items[:top_n]
    if not top:
        return {"top_n": 0}
    veto_n = sum(1 for r in top if str(r.get("strategy_action") or "") == "veto")
    untrade_n = sum(1 for r in top if not r.get("tradeable"))
    focus_n = sum(1 for r in top if r.get("hitrate_focus"))
    streak_ge3 = sum(
        1
        for r in items
        if int((r.get("theme_ctx") or {}).get("streak") or r.get("hitrate_streak") or 0)
        >= 3
    )
    return {
        "top_n": len(top),
        "top_veto_share": round(veto_n / len(top), 4),
        "top_untradeable_share": round(untrade_n / len(top), 4),
        "top_focus_share": round(focus_n / len(top), 4),
        "board_streak_ge3_n": streak_ge3,
        "board_n": len(items),
    }


def _reliability(board: dict[str, Any]) -> dict[str, Any]:
    items = board.get("items") or []
    deep_ok = sum(
        1
        for r in items
        if (r.get("deep_digest") or {}).get("ok")
        or (r.get("deep_report") or {}).get("ok")
    )
    missing_name = sum(1 for r in items if not (r.get("name") or "").strip())
    ladder = ladder_asof_ymd()
    asof = str(board.get("asof") or "")[:10]
    return {
        "asof": asof,
        "ladder_asof": ladder,
        "asof_aligned": bool(asof and ladder and asof == ladder),
        "stale_flag": bool(board.get("stale")),
        "deep_ok_n": deep_ok,
        "deep_ok_share": round(deep_ok / len(items), 4) if items else 0.0,
        "missing_name_n": missing_name,
        "hitrate_policy": board.get("hitrate_policy") or {},
        "weights": board.get("weights") or dict(DIM_WEIGHTS),
    }


def _variant_orders(items: list[dict[str, Any]]) -> dict[str, list[str]]:
    """三种排布：命中率闸 / 综合分 / 可交易优先(落地冠军)。"""
    by_composite = sorted(
        items,
        key=lambda r: (-float(r.get("composite") or 0), str(r.get("symbol") or "")),
    )
    hit_only = sorted(
        items,
        key=lambda r: (
            0 if int((r.get("theme_ctx") or {}).get("streak") or r.get("hitrate_streak") or 0) >= 3 else 1,
            -blend_score(r),
            -float(r.get("composite") or 0),
            str(r.get("symbol") or ""),
        ),
    )
    tradeable = [dict(r) for r in items]
    sort_board_rows(tradeable)
    return {
        "hitrate_gate": [r["symbol"] for r in hit_only[:5]],
        "composite_only": [r["symbol"] for r in by_composite[:5]],
        "tradeable_first": [r["symbol"] for r in tradeable[:5]],
    }


def _score_layout(
    m: dict[str, Any],
    rel: dict[str, Any],
    authenticity: dict[str, Any],
    *,
    variant: str,
    board_tradeable_n: int,
) -> dict[str, float]:
    """综合分：可信 40% + 顶部可解释 30% + 覆盖 20% + 对齐 10%。越高越好。"""
    auth = float(authenticity.get("composite_match_rate") or 0)
    top_explain = 1.0 - float(m.get("top_untradeable_share") or 0)
    # 全板无可交易时：顶部可解释改为「少把研究分误读成可做」——
    # 能显式沉底不可交易的变体加稳健分；否则只看 veto 占比打平。
    if board_tradeable_n == 0:
        top_explain = 1.0 - float(m.get("top_veto_share") or 0)
        if variant == "tradeable_first":
            top_explain = min(1.0, top_explain + 0.15)  # 规则前瞻正确
    elif variant == "tradeable_first":
        top_explain = min(1.0, top_explain + 0.05)
    cover = float(rel.get("deep_ok_share") or 0)
    align = 1.0 if rel.get("asof_aligned") else 0.0
    total = 0.40 * auth + 0.30 * top_explain + 0.20 * cover + 0.10 * align
    return {
        "authenticity": round(auth, 4),
        "top_explainability": round(top_explain, 4),
        "deep_coverage": round(cover, 4),
        "asof_align": round(align, 4),
        "total": round(total, 4),
    }


def audit(board: dict[str, Any]) -> dict[str, Any]:
    items = list(board.get("items") or [])
    checks = [_recompute_row(r) for r in items]
    match_n = sum(1 for c in checks if c["composite_match"])
    authenticity = {
        "n": len(checks),
        "composite_match_n": match_n,
        "composite_match_rate": round(match_n / len(checks), 4) if checks else 0.0,
        "samples": [
            {
                "symbol": items[i]["symbol"],
                **checks[i],
            }
            for i in range(min(3, len(checks)))
        ],
    }
    # theme 公式差异：playbook 可能因 eligibility 缺字段略偏，只记 theme 偏差
    theme_delta = []
    for i, c in enumerate(checks):
        try:
            theme_delta.append(
                abs(float(c["theme_stored"] or 0) - float(c["theme_recomputed"] or 0))
            )
        except (TypeError, ValueError):
            pass
    authenticity["theme_max_abs_delta"] = round(max(theme_delta), 4) if theme_delta else None
    authenticity["theme_mean_abs_delta"] = (
        round(sum(theme_delta) / len(theme_delta), 4) if theme_delta else None
    )

    hit_only = sorted(
        items,
        key=lambda r: (
            0 if int((r.get("theme_ctx") or {}).get("streak") or r.get("hitrate_streak") or 0) >= 3 else 1,
            -blend_score(r),
            -float(r.get("composite") or 0),
        ),
    )
    tradeable_sorted = [dict(r) for r in items]
    sort_board_rows(tradeable_sorted)
    composite_sorted = sorted(
        items,
        key=lambda r: (-float(r.get("composite") or 0), str(r.get("symbol") or "")),
    )
    layout_hit = _layout_metrics(hit_only)
    layout_tradeable = _layout_metrics(tradeable_sorted)
    layout_composite = _layout_metrics(composite_sorted)
    board_tradeable_n = sum(1 for r in items if r.get("tradeable"))

    rel = _reliability(board)
    orders = _variant_orders(items)
    scores = {
        "hitrate_gate": _score_layout(
            layout_hit, rel, authenticity, variant="hitrate_gate",
            board_tradeable_n=board_tradeable_n,
        ),
        "composite_only": _score_layout(
            layout_composite, rel, authenticity, variant="composite_only",
            board_tradeable_n=board_tradeable_n,
        ),
        "tradeable_first": _score_layout(
            layout_tradeable, rel, authenticity, variant="tradeable_first",
            board_tradeable_n=board_tradeable_n,
        ),
    }
    winner = max(scores.items(), key=lambda kv: (kv[1]["total"], kv[0] == "tradeable_first"))[0]
    return {
        "authenticity": authenticity,
        "reliability": rel,
        "layout": {
            "hitrate_gate": layout_hit,
            "composite_only": layout_composite,
            "tradeable_first": layout_tradeable,
        },
        "board_tradeable_n": board_tradeable_n,
        "top5": orders,
        "scores": scores,
        "winner": winner,
        "diagnosis": _diagnosis(layout_tradeable, rel, authenticity, winner),
    }


def _diagnosis(
    layout: dict[str, Any],
    rel: dict[str, Any],
    auth: dict[str, Any],
    winner: str,
) -> list[str]:
    notes: list[str] = []
    if (auth.get("composite_match_rate") or 0) >= 0.99:
        notes.append("综合分可按现行权重从六维精确复算，显示真实。")
    else:
        notes.append("综合分与权重点积存在偏差，需查写入链路。")
    if not rel.get("asof_aligned"):
        notes.append(
            f"asof={rel.get('asof')} 与天梯={rel.get('ladder_asof')} 未对齐，可靠性降级。"
        )
    else:
        notes.append("评分板 asof 与天梯交易日对齐。")
    if (layout.get("top_untradeable_share") or 0) >= 0.6:
        notes.append("顶部多为不可交易/veto，排布把「研究综合分」误读成「可做排序」。")
    if int(layout.get("board_streak_ge3_n") or 0) == 0:
        notes.append("当日无 streak≥3，命中率闸空转，应明示「观察池模式」。")
    notes.append(f"综合评估最优排布：{winner}")
    return notes


def _md(payload: dict[str, Any]) -> str:
    rel = payload["reliability"]
    auth = payload["authenticity"]
    scores = payload["scores"]
    lines = [
        "# 主线批研评分板 · 排布与数据可靠性审计",
        "",
        f"- asof `{rel.get('asof')}` · 天梯 `{rel.get('ladder_asof')}` · 对齐={rel.get('asof_aligned')}",
        f"- 综合分复算匹配率 **{auth.get('composite_match_rate')}** · 题材分 maxΔ={auth.get('theme_max_abs_delta')}",
        f"- 深报覆盖 {rel.get('deep_ok_n')}/{auth.get('n')} ({rel.get('deep_ok_share')})",
        f"- **总体最优排布：`{payload['winner']}`**",
        "",
        "## 排布变体综合分",
        "",
        "| 变体 | 总分 | 真实性 | 顶部可解释 | 深报覆盖 | asof对齐 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, s in sorted(scores.items(), key=lambda kv: -kv[1]["total"]):
        lines.append(
            f"| {k} | {s['total']:.3f} | {s['authenticity']:.3f} | "
            f"{s['top_explainability']:.3f} | {s['deep_coverage']:.3f} | {s['asof_align']:.1f} |"
        )
    lines.extend(["", "## 诊断", ""])
    for n in payload.get("diagnosis") or []:
        lines.append(f"- {n}")
    lines.extend(["", "## Top5", ""])
    for k, syms in (payload.get("top5") or {}).items():
        lines.append(f"- `{k}`: {', '.join(syms)}")
    lines.append("")
    lines.append("NOT_REAL_INTENT")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    args = ap.parse_args()
    board = load_daily_board(args.asof, fallback_latest=True)
    if not board or not board.get("items"):
        path = store_path(args.asof) if args.asof else None
        print("no board", path, flush=True)
        return 1
    payload = audit(board)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(payload), encoding="utf-8")
    print(json.dumps({"winner": payload["winner"], "scores": payload["scores"], "path": str(OUT_MD)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
