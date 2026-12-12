# -*- coding: utf-8 -*-
"""题材日池 × 连板日池 交叉相关分析（研究口径，NOT_REAL_INTENT）。"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import sys

ROOT = Path(__file__).resolve().parents[1]
# scripts/deploy 会遮蔽仓库根 deploy 包
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.app_server import POOL_P  # noqa: E402
from quant.pool.store import PoolStore  # noqa: E402
from quant.pool.theme_day import load_day_snapshot  # noqa: E402
from quant.pool.theme_dynamics import (  # noqa: E402
    classify_fund_dynamics,
    classify_theme_dynamics,
    list_day_asofs,
    _theme_hit,
)


def _f(x):
    try:
        if x is None or x == "":
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def group_mean(rows, key, metric="dump_pct"):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r.get(key)].append(r.get(metric))
    out = {}
    for k, vs in buckets.items():
        xs = [v for v in vs if v is not None]
        out[str(k)] = {
            "n": len(xs),
            "mean": round(mean(xs), 4) if xs else None,
            "median": round(median(xs), 4) if xs else None,
        }
    return out


def bool_contrast(rows, flag, metric="dump_pct"):
    a = [r[metric] for r in rows if r.get(flag) and r.get(metric) is not None]
    b = [r[metric] for r in rows if (not r.get(flag)) and r.get(metric) is not None]
    return {
        "flag": flag,
        "metric": metric,
        "true_n": len(a),
        "true_mean": round(mean(a), 4) if a else None,
        "false_n": len(b),
        "false_mean": round(mean(b), 4) if b else None,
        "lift": round(mean(a) - mean(b), 4) if a and b else None,
    }


def corr_xy(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 8:
        return None, len(pairs)
    mx = mean(p[0] for p in pairs)
    my = mean(p[1] for p in pairs)
    num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    denx = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs))
    deny = math.sqrt(sum((p[1] - my) ** 2 for p in pairs))
    if denx == 0 or deny == 0:
        return None, len(pairs)
    return round(num / (denx * deny), 4), len(pairs)


def main():
    store = PoolStore(POOL_P)
    lb_pools = [
        p
        for p in store.list_pools("backtest")
        if str(p.get("id", "")).startswith("bt_lianban_") and p["id"] != "bt_lianban_2w"
    ]
    lb_by_day = {}
    for p in lb_pools:
        dig = "".join(ch for ch in p["id"] if ch.isdigit())
        if len(dig) != 8:
            continue
        ymd = f"{dig[:4]}-{dig[4:6]}-{dig[6:8]}"
        rows = (p.get("resolved") or {}).get("member_rows") or []
        lb_by_day[ymd] = rows

    asofs = sorted(set(list_day_asofs()) & set(lb_by_day.keys()))
    records = []
    theme_day_stats = []

    for ymd in asofs:
        snap = load_day_snapshot(ymd) or {}
        root = snap.get("root_resolved") or {}
        dig = root.get("stock_digest") or {}
        by_code = {}
        for k, v in dig.items():
            if not isinstance(v, dict):
                continue
            c = "".join(ch for ch in str(v.get("code") or k) if ch.isdigit())[-6:]
            if c:
                by_code[c] = v
        for row in root.get("member_rows") or []:
            c = "".join(ch for ch in str(row.get("code") or "") if ch.isdigit())[-6:]
            if c and c not in by_code:
                by_code[c] = row

        dyn = classify_theme_dynamics(asof=ymd, today_concepts=snap.get("concepts"))
        fund = classify_fund_dynamics(asof=ymd, prev_asof=dyn.get("prev_asof"))
        reclaim = {r["name"] for r in dyn["reclaim"]}
        exit_t = {r["name"] for r in dyn["exit"]}
        decay = {r["name"] for r in dyn["decay"]}
        fund_in = {r["name"] for r in (fund.get("fund_in") or [])}
        fund_out = {r["name"] for r in (fund.get("fund_out") or [])}
        concepts = {
            c["name"]: c for c in (snap.get("concepts") or []) if c.get("name")
        }

        lb_rows = lb_by_day[ymd]
        in_theme = 0

        def hit(theme_name: str, s: set[str]) -> bool:
            tn = str(theme_name or "").strip()
            if not tn:
                return False
            if tn in s:
                return True
            return any(_theme_hit(tn, {x}) for x in s)

        for r in lb_rows:
            code = "".join(ch for ch in str(r.get("code") or "") if ch.isdigit())[-6:]
            td = by_code.get(code) or {}
            tn = str(r.get("theme_name") or td.get("theme_name") or "").strip()
            in_proj = bool(td)
            if in_proj:
                in_theme += 1
            rec = {
                "asof": ymd,
                "code": code,
                "name": r.get("name"),
                "theme": tn,
                "lbts": int(r.get("lbts") or 0),
                "pct_chg": _f(r.get("pct_chg")),
                "since_pct": _f(r.get("since_pct")),
                "dump_pct": _f(r.get("dump_pct")),
                "turnover_pct": _f(r.get("turnover_pct")),
                "amount_wan": _f(r.get("amount_wan")),
                "in_theme_proj": in_proj,
                "lane": td.get("lane"),
                "role": td.get("stock_role") or td.get("stock_role_zh"),
                "reclaim": hit(tn, reclaim),
                "exit": hit(tn, exit_t),
                "decay": hit(tn, decay),
                "fund_in": hit(tn, fund_in),
                "fund_out": hit(tn, fund_out),
                "concept_height": None,
                "concept_seal": None,
            }
            for cn, crow in concepts.items():
                if tn and (_theme_hit(tn, {cn}) or tn == cn):
                    rec["concept_height"] = _f(crow.get("height"))
                    rec["concept_seal"] = _f(crow.get("seal"))
                    break
            records.append(rec)

        theme_day_stats.append(
            {
                "asof": ymd,
                "lb_n": len(lb_rows),
                "theme_proj_n": len(by_code),
                "overlap": in_theme,
                "overlap_pct": round(100 * in_theme / max(1, len(lb_rows)), 1),
                "reclaim_n": len(reclaim),
                "fund_in_n": len(fund_in),
                "fund_out_n": len(fund_out),
            }
        )

    lane_stats = group_mean(records, "lane", "dump_pct")
    role_stats = group_mean(records, "role", "dump_pct")
    lbts_stats = group_mean(records, "lbts", "dump_pct")

    flags = []
    for fl in ["in_theme_proj", "reclaim", "exit", "decay", "fund_in", "fund_out"]:
        flags.append(bool_contrast(records, fl, "dump_pct"))
        flags.append(bool_contrast(records, fl, "since_pct"))

    h_dump, n_hd = corr_xy(
        [r["concept_height"] for r in records], [r["dump_pct"] for r in records]
    )
    h_lbts, n_hl = corr_xy(
        [r["concept_height"] for r in records], [r["lbts"] for r in records]
    )
    seal_dump, n_sd = corr_xy(
        [r["concept_seal"] for r in records], [r["dump_pct"] for r in records]
    )
    amt_dump, n_ad = corr_xy(
        [r["amount_wan"] for r in records], [r["dump_pct"] for r in records]
    )
    to_dump, n_td = corr_xy(
        [r["turnover_pct"] for r in records], [r["dump_pct"] for r in records]
    )
    lbts_dump, n_ld = corr_xy(
        [r["lbts"] for r in records], [r["dump_pct"] for r in records]
    )

    theme_agg = []
    by_theme_day = defaultdict(list)
    for r in records:
        if r["theme"]:
            by_theme_day[(r["asof"], r["theme"])].append(r)
    for (ymd, th), rs in by_theme_day.items():
        dumps = [x["dump_pct"] for x in rs if x["dump_pct"] is not None]
        theme_agg.append(
            {
                "asof": ymd,
                "theme": th,
                "n": len(rs),
                "mean_lbts": mean(x["lbts"] for x in rs),
                "mean_dump": mean(dumps) if dumps else None,
                "fund_in": any(x["fund_in"] for x in rs),
                "fund_out": any(x["fund_out"] for x in rs),
                "reclaim": any(x["reclaim"] for x in rs),
                "decay": any(x["decay"] for x in rs),
                "max_height": max((x["concept_height"] or 0) for x in rs),
            }
        )

    def theme_flag_lift(flag):
        a = [t["mean_dump"] for t in theme_agg if t[flag] and t["mean_dump"] is not None]
        b = [
            t["mean_dump"]
            for t in theme_agg
            if (not t[flag]) and t["mean_dump"] is not None
        ]
        return {
            "flag": flag,
            "true_n": len(a),
            "true_mean_dump": round(mean(a), 4) if a else None,
            "false_n": len(b),
            "false_mean_dump": round(mean(b), 4) if b else None,
            "lift": round(mean(a) - mean(b), 4) if a and b else None,
        }

    theme_lifts = [theme_flag_lift(f) for f in ["fund_in", "fund_out", "reclaim", "decay"]]

    cont = []
    for i, ymd in enumerate(asofs[:-1]):
        nxt = asofs[i + 1]
        s1 = {
            "".join(ch for ch in str(r.get("code") or "") if ch.isdigit())[-6:]
            for r in lb_by_day[nxt]
        }
        for r in records:
            if r["asof"] != ymd:
                continue
            cont.append({**r, "continue_next": r["code"] in s1})

    cont_by_lane = {}
    for lane in sorted({c.get("lane") for c in cont}, key=lambda x: str(x)):
        xs = [c for c in cont if c.get("lane") == lane]
        if not xs:
            continue
        rate = sum(1 for c in xs if c["continue_next"]) / len(xs)
        cont_by_lane[str(lane)] = {"n": len(xs), "continue_rate": round(rate, 3)}

    cont_flags = []
    for fl in ["fund_in", "fund_out", "reclaim", "decay", "in_theme_proj"]:
        a = [c for c in cont if c.get(fl)]
        b = [c for c in cont if not c.get(fl)]
        ra = sum(1 for c in a if c["continue_next"]) / max(1, len(a))
        rb = sum(1 for c in b if c["continue_next"]) / max(1, len(b))
        cont_flags.append(
            {
                "flag": fl,
                "true_rate": round(ra, 3),
                "true_n": len(a),
                "false_rate": round(rb, 3),
                "false_n": len(b),
                "lift_pp": round(100 * (ra - rb), 2),
            }
        )
    for thr in [1, 2, 3]:
        a = [c for c in cont if c["lbts"] >= thr]
        cont_flags.append(
            {
                "flag": f"lbts>={thr}",
                "true_rate": round(
                    sum(1 for c in a if c["continue_next"]) / max(1, len(a)), 3
                ),
                "true_n": len(a),
                "false_rate": None,
                "false_n": None,
                "lift_pp": None,
            }
        )

    # lane composition of lianban
    lane_share = defaultdict(int)
    for r in records:
        lane_share[str(r.get("lane") or "none")] += 1

    result = {
        "intent_flag": "NOT_REAL_INTENT",
        "asofs": asofs,
        "n_stock_days": len(records),
        "overlap_by_day": theme_day_stats,
        "lane_share": dict(lane_share),
        "pearson": {
            "concept_height_vs_dump_pct": {"r": h_dump, "n": n_hd},
            "concept_height_vs_lbts": {"r": h_lbts, "n": n_hl},
            "concept_seal_vs_dump_pct": {"r": seal_dump, "n": n_sd},
            "amount_wan_vs_dump_pct": {"r": amt_dump, "n": n_ad},
            "turnover_vs_dump_pct": {"r": to_dump, "n": n_td},
            "lbts_vs_dump_pct": {"r": lbts_dump, "n": n_ld},
        },
        "lane_dump": lane_stats,
        "role_dump": role_stats,
        "lbts_dump": lbts_stats,
        "flag_contrasts": flags,
        "theme_level_lifts": theme_lifts,
        "continue_by_lane": cont_by_lane,
        "continue_flags": cont_flags,
    }
    outp = ROOT / "outputs" / "theme_lanes" / "theme_lianban_corr_v1.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("wrote", outp)


if __name__ == "__main__":
    main()
