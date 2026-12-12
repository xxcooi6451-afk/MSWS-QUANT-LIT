"""path_vote vs 基线对照评估 + 并分门禁。

流程：
  1) 可选：先跑日批（缺文件则自动补）
  2) 同日对齐：path_vote / radar5d / event_tree / overlap Top1
  3) 次日同题材涨停数（缺次日 → missing）
  4) 门禁：path_vote 中位数 ≥ overlap，或胜出天数 ≥55%

用法：
  python scripts/theme_path_vote_eval.py --days 20
  python scripts/theme_path_vote_eval.py --days 20 --no-batch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402

OUT_DIR = os.environ.get(
    "VIBE_THEME_PATH_VOTE_DIR",
    str(_REPO / "outputs" / "theme_path_vote"),
)
REPORT_DIR = str(Path(OUT_DIR) / "eval")


def _d8(s: str) -> str:
    return str(s or "").replace("-", "")[:8]


def _norm_theme(name: str) -> str:
    n = str(name or "").strip()
    return n.removesuffix("概念")


def _theme_match(a: str, b: str) -> bool:
    x, y = _norm_theme(a), _norm_theme(b)
    if not x or not y:
        return False
    return x == y or x in y or y in x


def _pick_dates(days: int, start: str | None, end: str | None) -> list[str]:
    all_d = tr.list_ladder_dates(limit=max(days + 5, 60))
    if start or end:
        s = _d8(start) if start else "00000000"
        e = _d8(end) if end else "99999999"
        return [d for d in all_d if s <= d <= e]
    return all_d[-days:] if days and len(all_d) > days else all_d


def _next_date(dates: list[str], d8: str) -> str | None:
    try:
        i = dates.index(d8)
    except ValueError:
        return None
    if i + 1 >= len(dates):
        return None
    return dates[i + 1]


def _load_path_vote_day(d8: str, out_dir: str) -> dict[str, Any]:
    path = Path(out_dir) / f"{d8}.json"
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    slim_src = tr.get_path_vote(date=d8)
    # 不强制写盘；调用方可先 batch
    return {
        "ok": slim_src.get("ok"),
        "trade_date": slim_src.get("trade_date"),
        "degraded": slim_src.get("degraded"),
        "strongest": slim_src.get("strongest"),
        "themes": (slim_src.get("themes") or [])[:5],
        "n_assigned": slim_src.get("n_assigned"),
    }


def _baselines(d8: str) -> dict[str, Any]:
    """同日 Top1：radar / event_tree / overlap。"""
    out: dict[str, Any] = {
        "radar": None,
        "event_tree": None,
        "overlap": None,
    }

    try:
        radar = tr.get_theme_radar(top_n=5, date=d8)
        themes = radar.get("themes") or []
        if themes:
            out["radar"] = {
                "theme": themes[0].get("name"),
                "score": themes[0].get("score"),
                "overlap_count": themes[0].get("overlap_count"),
            }
    except Exception as e:
        out["radar_error"] = str(e)

    try:
        tree = tr.get_event_tree(d8)
        nodes = tree.get("nodes") or []
        if nodes:
            # 节点已按规模排序（build_event_tree）
            n0 = nodes[0]
            out["event_tree"] = {
                "theme": n0.get("label") or n0.get("theme"),
                "zt_count": n0.get("size") or len(n0.get("stocks") or []),
            }
    except Exception as e:
        out["event_tree_error"] = str(e)

    store = tr._open_store()
    try:
        if store is not None:
            rows = store.zt_concept_overlap(
                tr._ymd(d8), kind="GN", min_members=5, max_members=800
            )
            if rows:
                # overlap 通常已按 overlap_count 降序
                best = max(rows, key=lambda r: int(r.get("overlap_count") or 0))
                out["overlap"] = {
                    "theme": best.get("name"),
                    "overlap_count": int(best.get("overlap_count") or 0),
                    "member_count": int(best.get("member_count") or 0),
                }
    except Exception as e:
        out["overlap_error"] = str(e)
    finally:
        if store is not None:
            store.close()

    return out


def _member_codes_for_theme(theme: str, d8: str) -> list[str]:
    """题材成分：事件树同名节点优先，否则 GN。"""
    if not theme:
        return []
    codes: list[str] = []
    try:
        tree = tr.get_event_tree(d8)
        for n in tree.get("nodes") or []:
            lab = str(n.get("label") or "")
            if _theme_match(lab, theme):
                for s in n.get("stocks") or []:
                    c = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[
                        -6:
                    ]
                    if len(c) == 6:
                        codes.append(c)
                break
    except Exception:
        pass

    # 次日标签用完整 GN 成分（避免事件树窄节点系统性低估 path_vote）
    store = tr._open_store()
    try:
        if store is not None:
            rows = store.conn.execute(
                "SELECT concept_id, name, member_count FROM concept WHERE kind='GN' "
                "ORDER BY member_count ASC"
            ).fetchall()
            for r in rows:
                if _theme_match(r["name"], theme):
                    for m in store.members_of(r["concept_id"]):
                        c = "".join(
                            ch for ch in str(m.get("code") or "") if ch.isdigit()
                        )[-6:]
                        if len(c) == 6:
                            codes.append(c)
                    break
    finally:
        if store is not None:
            store.close()

    return list(dict.fromkeys(codes))


def next_day_theme_zt(
    theme: str,
    d8: str,
    next_d8: str | None,
) -> dict[str, Any]:
    """次日同题材涨停数。"""
    if not next_d8 or not tr.ladder_file_exists(next_d8):
        return {"missing": True, "count": None, "promote": None}
    if not theme:
        return {"missing": False, "count": 0, "promote": 0.0, "reason": "empty_theme"}

    members = set(_member_codes_for_theme(theme, d8))
    nxt = tr.load_stock_ladder(next_d8, fallback_latest=False)
    if not nxt:
        return {"missing": True, "count": None, "promote": None}

    # 当日归属涨停（用于晋级率分母）
    today = tr.load_stock_ladder(d8, fallback_latest=False)
    today_codes = {
        "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        for s in today
    }
    today_in_theme = today_codes & members if members else set()

    hit = 0
    promote = 0
    for s in nxt:
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        theme_field = str(s.get("theme") or s.get("reason") or "")
        in_members = code in members if members else False
        label_hit = _theme_match(theme, theme_field) if theme_field else False
        if in_members or label_hit:
            hit += 1
            if code in today_in_theme and int(s.get("lbts") or 0) >= 2:
                promote += 1

    denom = len(today_in_theme) or 1
    return {
        "missing": False,
        "count": hit,
        "promote": round(promote / denom, 4),
        "promote_n": promote,
        "members_n": len(members),
        "today_in_theme": len(today_in_theme),
    }


def _median(xs: list[float]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return None
    return float(statistics.median(vals))


def _mean(xs: list[float]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _paired_wins(a: list[float | None], b: list[float | None]) -> dict[str, Any]:
    wins = losses = ties = 0
    diffs = []
    for x, y in zip(a, b, strict=False):
        if x is None or y is None:
            continue
        d = float(x) - float(y)
        diffs.append(d)
        if d > 0:
            wins += 1
        elif d < 0:
            losses += 1
        else:
            ties += 1
    n = wins + losses + ties
    # 简易 paired t（n>=5）
    t_stat = None
    if len(diffs) >= 5:
        mu = sum(diffs) / len(diffs)
        var = sum((d - mu) ** 2 for d in diffs) / max(len(diffs) - 1, 1)
        se = math.sqrt(var / len(diffs)) if var > 0 else 0.0
        t_stat = (mu / se) if se > 1e-12 else None
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / n, 4) if n else None,
        "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "t_stat": round(t_stat, 4) if t_stat is not None else None,
    }


def _path_gate(
    med_pv: float | None,
    med_ov: float | None,
    cmp_ov: dict[str, Any],
) -> tuple[bool, str]:
    usable = cmp_ov["n"] or 0
    win_rate = cmp_ov.get("win_rate") or 0.0
    if usable < 5:
        return False, f"有效对照日不足（n={usable}<5），禁止并分"
    if med_pv is not None and med_ov is not None and med_pv >= med_ov:
        return True, f"path_vote 次日同题材涨停中位数 {med_pv} ≥ overlap {med_ov}"
    if win_rate >= 0.55:
        return (
            True,
            f"path_vote 相对 overlap 胜出天数占比 {win_rate:.0%} ≥ 55%",
        )
    return False, (
        f"FAIL：中位数 pv={med_pv} vs ov={med_ov}；"
        f"胜率={win_rate:.0%}（n={usable}）。禁止写入五维加权。"
    )


def evaluate(dates: list[str], out_dir: str) -> dict[str, Any]:
    all_ladder = tr.list_ladder_dates(limit=80)
    rows = []
    for d8 in dates:
        pv = _load_path_vote_day(d8, out_dir)
        strongest = pv.get("strongest") or {}
        pv_theme = strongest.get("theme") if isinstance(strongest, dict) else None
        base = _baselines(d8)
        nxt = _next_date(all_ladder, d8)

        metrics = {}
        for key, theme in (
            ("path_vote", pv_theme),
            ("radar", (base.get("radar") or {}).get("theme")),
            ("event_tree", (base.get("event_tree") or {}).get("theme")),
            ("overlap", (base.get("overlap") or {}).get("theme")),
        ):
            metrics[key] = {
                "theme": theme,
                "next": next_day_theme_zt(theme or "", d8, nxt),
            }

        rows.append(
            {
                "date": d8,
                "next_date": nxt,
                "path_vote_degraded": pv.get("degraded"),
                "n_assigned": pv.get("n_assigned"),
                "baselines": {
                    "path_vote": {
                        "theme": pv_theme,
                        "votes": strongest.get("votes")
                        if isinstance(strongest, dict)
                        else None,
                    },
                    "radar": base.get("radar"),
                    "event_tree": base.get("event_tree"),
                    "overlap": base.get("overlap"),
                },
                "next_zt": {k: v["next"] for k, v in metrics.items()},
            }
        )

    def _series(method: str) -> list[float | None]:
        out = []
        for r in rows:
            nxt = r["next_zt"].get(method) or {}
            if nxt.get("missing"):
                out.append(None)
            else:
                out.append(nxt.get("count"))
        return out

    pv_s = _series("path_vote")
    ov_s = _series("overlap")
    rd_s = _series("radar")
    et_s = _series("event_tree")

    cmp_ov = _paired_wins(pv_s, ov_s)
    cmp_rd = _paired_wins(pv_s, rd_s)

    med_pv = _median([x for x in pv_s if x is not None])
    med_ov = _median([x for x in ov_s if x is not None])
    gate_pass, gate_reason = _path_gate(med_pv, med_ov, cmp_ov)

    return {
        "ok": True,
        "as_of": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_days": len(dates),
        "dates": dates,
        "rows": rows,
        "summary": {
            "path_vote": {
                "median_next_zt": med_pv,
                "mean_next_zt": _mean([x for x in pv_s if x is not None]),
            },
            "overlap": {
                "median_next_zt": med_ov,
                "mean_next_zt": _mean([x for x in ov_s if x is not None]),
            },
            "radar": {
                "median_next_zt": _median([x for x in rd_s if x is not None]),
                "mean_next_zt": _mean([x for x in rd_s if x is not None]),
            },
            "event_tree": {
                "median_next_zt": _median([x for x in et_s if x is not None]),
                "mean_next_zt": _mean([x for x in et_s if x is not None]),
            },
            "vs_overlap": cmp_ov,
            "vs_radar": cmp_rd,
        },
        "gate": {
            "pass": gate_pass,
            "reason": gate_reason,
            "path_in_score_allowed": gate_pass,
        },
    }


def _write_markdown(report: dict[str, Any], path: str) -> None:
    g = report["gate"]
    s = report["summary"]
    lines = [
        "# 题材路径共振对照评估",
        "",
        f"- 生成：`{report['as_of']}`",
        f"- 交易日数：{report['n_days']}（{report['dates'][0]} → "
        f"{report['dates'][-1]}）",
        f"- **门禁**：`{'PASS' if g['pass'] else 'FAIL'}` — {g['reason']}",
        f"- 允许并入五维 `path`：{'是' if g['path_in_score_allowed'] else '否'}",
        "",
        "## 次日同题材涨停数",
        "",
        "| 方法 | 中位数 | 均值 |",
        "|------|--------|------|",
    ]
    for k, label in (
        ("path_vote", "path_vote"),
        ("overlap", "overlap Top1"),
        ("radar", "radar5d Top1"),
        ("event_tree", "event_tree Top1"),
    ):
        m = s[k]
        lines.append(f"| {label} | {m['median_next_zt']} | {m['mean_next_zt']} |")
    vo = s["vs_overlap"]
    lines += [
        "",
        "## path_vote vs overlap",
        "",
        f"- n={vo['n']} wins={vo['wins']} losses={vo['losses']} ties={vo['ties']}",
        f"- win_rate={vo['win_rate']} mean_diff={vo['mean_diff']} t={vo['t_stat']}",
        "",
        "## 逐日 Top1",
        "",
        "| 日期 | path_vote | overlap | radar | event | pv次日ZT | ov次日ZT |",
        "|------|-----------|---------|-------|-------|----------|----------|",
    ]
    for r in report["rows"]:
        b = r["baselines"]
        nz = r["next_zt"]

        def _t(key: str, b=b) -> str:
            return (b.get(key) or {}).get("theme") or "-"

        def _c(key: str, nz=nz) -> str:
            n = nz.get(key) or {}
            if n.get("missing"):
                return "missing"
            return str(n.get("count"))

        lines.append(
            f"| {r['date']} | {_t('path_vote')} | {_t('overlap')} | {_t('radar')} | "
            f"{_t('event_tree')} | {_c('path_vote')} | {_c('overlap')} |"
        )
    lines.append("")
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description="path_vote 对照评估")
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--no-batch", action="store_true", help="不自动补跑日批")
    ap.add_argument("--force-batch", action="store_true")
    args = ap.parse_args()

    dates = _pick_dates(args.days, args.start, args.end)
    if not dates:
        print("[fail] 无可用天梯日期")
        return 1

    # 末日前一日才有「次日」标签；评估窗口保留全部，missing 自行标记
    if not args.no_batch:
        import importlib.util

        batch_path = _REPO / "scripts" / "theme_path_vote_batch.py"
        spec = importlib.util.spec_from_file_location(
            "theme_path_vote_batch", batch_path
        )
        assert spec and spec.loader
        batch_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch_mod)

        Path(args.out).mkdir(parents=True, exist_ok=True)
        for d8 in dates:
            path = Path(args.out) / f"{d8}.json"
            if path.is_file() and not args.force_batch:
                continue
            print(f"[batch] {d8} ...")
            slim = batch_mod.run_one(d8)
            with path.open("w", encoding="utf-8") as f:
                json.dump(slim, f, ensure_ascii=False, indent=2, default=str)

    print(f"[eval] days={len(dates)} {dates[0]}→{dates[-1]}")
    report = evaluate(dates, args.out)
    Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = str(Path(REPORT_DIR) / f"eval_{stamp}.json")
    md_path = str(Path(REPORT_DIR) / f"eval_{stamp}.md")
    latest_json = str(Path(REPORT_DIR) / "latest.json")
    latest_md = str(Path(REPORT_DIR) / "latest.md")

    with Path(json_path).open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    _write_markdown(report, md_path)
    with Path(latest_json).open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    _write_markdown(report, latest_md)

    g = report["gate"]
    s = report["summary"]
    print(
        json.dumps(
            {
                "gate": "PASS" if g["pass"] else "FAIL",
                "reason": g["reason"],
                "path_in_score_allowed": g["path_in_score_allowed"],
                "median_pv": s["path_vote"]["median_next_zt"],
                "median_ov": s["overlap"]["median_next_zt"],
                "vs_overlap": s["vs_overlap"],
                "report_md": latest_md,
                "report_json": latest_json,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if g["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
