"""题材日池 · 跨日变化轴：回流 / 掉出 / 衰减。

仅用已落盘的日快照差分，不另造成员源。研究投影 ≠ 买卖建议。
"""
from __future__ import annotations

import logging
import time
from typing import Any

from quant.pool.store import PoolStore, normalize_codes, _norm_code as market_code
from quant.pool.theme_day import day_snapshot_dir, load_day_snapshot, _ymd
from quant.pool.theme_lanes import INTENT_FLAG, POOL_ROOT

logger = logging.getLogger(__name__)

POOL_DYNAMICS = "theme_dynamics"
POOL_DYN_RECLAIM = "theme_dyn_reclaim"
POOL_DYN_EXIT = "theme_dyn_exit"
POOL_DYN_DECAY = "theme_dyn_decay"
POOL_DYN_FUND_IN = "theme_dyn_fund_in"
POOL_DYN_FUND_OUT = "theme_dyn_fund_out"

DYN_ZH = {
    "reclaim": "回流",
    "exit": "掉出",
    "decay": "衰减",
    "fund_in": "资金回流",
    "fund_out": "资金转出",
}

# 净流入翻转噪音门：绝对额 ≥ 0.5 亿
FUND_MIN_ABS_NET = 5.0e7
FUND_TOP_N = 30


def list_day_asofs() -> list[str]:
    """已有日快照 asof，升序 YYYY-MM-DD。"""
    root = day_snapshot_dir()
    if not root.is_dir():
        return []
    out: list[str] = []
    for p in sorted(root.glob("????????.json")):
        stem = p.stem
        if len(stem) == 8 and stem.isdigit():
            out.append(f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}")
    return out


def _prev_asof(asof: str, asofs: list[str] | None = None) -> str | None:
    ymd = _ymd(asof)
    dates = asofs if asofs is not None else list_day_asofs()
    if ymd in dates:
        i = dates.index(ymd)
        return dates[i - 1] if i > 0 else None
    earlier = [d for d in dates if d < ymd]
    return earlier[-1] if earlier else None


def _lookback_asofs(asof: str, *, lookback: int = 10, asofs: list[str] | None = None) -> list[str]:
    """asof 之前最多 lookback 个交易日快照（不含当日）。"""
    ymd = _ymd(asof)
    dates = asofs if asofs is not None else list_day_asofs()
    earlier = [d for d in dates if d < ymd]
    return earlier[-max(1, lookback) :] if earlier else []


def _concept_map(concepts: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in concepts or []:
        name = str(c.get("name") or c.get("theme") or c.get("concept") or "").strip()
        if not name:
            continue
        height = c.get("height")
        seal = c.get("seal")
        count = c.get("count")
        try:
            height_n = float(height) if height is not None else None
        except (TypeError, ValueError):
            height_n = None
        try:
            seal_n = int(seal) if seal is not None else None
        except (TypeError, ValueError):
            seal_n = None
        try:
            count_n = int(count) if count is not None else None
        except (TypeError, ValueError):
            count_n = None
        out[name] = {
            "name": name,
            "height": height_n,
            "seal": seal_n,
            "count": count_n,
            "lead": c.get("lead") or "",
        }
    return out


def _hist_names(asofs: list[str]) -> set[str]:
    names: set[str] = set()
    for d in asofs:
        snap = load_day_snapshot(d)
        if not snap:
            continue
        names.update(_concept_map(snap.get("concepts") or []).keys())
    return names


def classify_theme_dynamics(
    *,
    asof: str,
    today_concepts: list[dict[str, Any]] | None = None,
    prev_concepts: list[dict[str, Any]] | None = None,
    lookback: int = 10,
) -> dict[str, Any]:
    """板块天梯差分 → 回流 / 掉出 / 衰减。"""
    ymd = _ymd(asof)
    dates = list_day_asofs()
    prev = _prev_asof(ymd, dates)
    look = _lookback_asofs(ymd, lookback=lookback, asofs=dates)

    if today_concepts is None:
        snap = load_day_snapshot(ymd) or {}
        today_concepts = list(snap.get("concepts") or [])
    if prev_concepts is None:
        if prev:
            prev_snap = load_day_snapshot(prev) or {}
            prev_concepts = list(prev_snap.get("concepts") or [])
        else:
            prev_concepts = []

    today = _concept_map(today_concepts)
    yesterday = _concept_map(prev_concepts)
    # 历史窗不含昨日本身时仍覆盖更早；回流=今日有、昨日无、更早窗出现过
    hist_only = [d for d in look if d != prev]
    hist = _hist_names(hist_only) if hist_only else set()

    reclaim: list[dict[str, Any]] = []
    exit_rows: list[dict[str, Any]] = []
    decay: list[dict[str, Any]] = []

    for name, row in today.items():
        if name not in yesterday:
            if name in hist:
                reclaim.append({
                    **row,
                    "tag": "reclaim",
                    "tag_zh": DYN_ZH["reclaim"],
                    "reason": f"昨日未上榜，近{len(hist_only)}日曾出现",
                })
            continue
        prev_row = yesterday[name]
        h0, h1 = prev_row.get("height"), row.get("height")
        s0, s1 = prev_row.get("seal"), row.get("seal")
        height_decay = (
            h0 is not None and h1 is not None and h0 > 0 and h1 <= h0 * 0.6
        )
        seal_decay = (
            s0 is not None and s1 is not None and s0 >= 2 and (s0 - s1) >= 2
        )
        if height_decay or seal_decay:
            bits = []
            if height_decay:
                bits.append(f"高度 {h0}→{h1}")
            if seal_decay:
                bits.append(f"封板 {s0}→{s1}")
            decay.append({
                **row,
                "tag": "decay",
                "tag_zh": DYN_ZH["decay"],
                "prev_height": h0,
                "prev_seal": s0,
                "reason": "；".join(bits) or "关注度下滑",
            })

    for name, row in yesterday.items():
        if name not in today:
            exit_rows.append({
                **row,
                "tag": "exit",
                "tag_zh": DYN_ZH["exit"],
                "reason": "昨日在天梯、今日跌出 Top 榜",
            })

    reclaim.sort(key=lambda x: (-(x.get("height") or 0), x["name"]))
    exit_rows.sort(key=lambda x: (-(x.get("height") or 0), x["name"]))
    decay.sort(key=lambda x: (-(x.get("prev_height") or 0), x["name"]))

    return {
        "asof": ymd,
        "prev_asof": prev,
        "lookback_n": len(hist_only),
        "lookback_asofs": hist_only,
        "reclaim": reclaim,
        "exit": exit_rows,
        "decay": decay,
        "counts": {
            "reclaim": len(reclaim),
            "exit": len(exit_rows),
            "decay": len(decay),
        },
        "intent_flag": INTENT_FLAG,
    }


def _digest_index_from_snap(snap: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """code6 / symbol → digest；优先根池 stock_digest，其次各池 member_rows。"""
    out: dict[str, dict[str, Any]] = {}
    if not snap:
        return out
    root = (snap.get("root_resolved") or {})
    digest = root.get("stock_digest") or {}
    if isinstance(digest, dict):
        for k, v in digest.items():
            if isinstance(v, dict):
                out[str(k)] = v
                code = str(v.get("code") or "")
                if code:
                    out[code] = v
    pools = snap.get("pools") or {}
    root_pool = pools.get(POOL_ROOT) or {}
    resolved = root_pool.get("resolved") or {}
    for row in resolved.get("member_rows") or []:
        if not isinstance(row, dict):
            continue
        code = str(row.get("code") or "")
        sym = str(row.get("symbol") or "")
        if code:
            out.setdefault(code, row)
        if sym:
            out.setdefault(sym, row)
    return out


def _norm_theme_key(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    try:
        from quant.analysis.theme_alias import normalize_theme_label

        s = normalize_theme_label(s) or s
    except Exception:
        pass
    return s.replace("概念", "").replace("板块", "").strip().lower()


def _theme_hit(theme_name: str, themes: set[str]) -> str | None:
    """精确或去后缀模糊命中；返回命中的 themes 键。"""
    tn = str(theme_name or "").strip()
    if not tn:
        return None
    if tn in themes:
        return tn
    key = _norm_theme_key(tn)
    if not key:
        return None
    for t in themes:
        tk = _norm_theme_key(t)
        if not tk:
            continue
        if key == tk or key in tk or tk in key:
            return t
    return None


def _codes_for_themes(
    digests: dict[str, dict[str, Any]],
    themes: set[str],
) -> list[str]:
    if not themes:
        return []
    codes: list[str] = []
    seen: set[str] = set()
    for dig in digests.values():
        tn = str(dig.get("theme_name") or "").strip()
        if not tn or not _theme_hit(tn, themes):
            continue
        sym = str(dig.get("symbol") or "") or market_code(str(dig.get("code") or ""))
        if not sym or sym in seen:
            continue
        seen.add(sym)
        codes.append(sym)
    return codes


def classify_fund_dynamics(
    *,
    asof: str,
    prev_asof: str | None = None,
    min_abs_net: float = FUND_MIN_ABS_NET,
    top_n: int = FUND_TOP_N,
) -> dict[str, Any]:
    """概念净流入翻转 → 资金回流 / 资金转出。

    回流：昨≤0 且 今>门槛；转出：昨≥门槛 且 今<0。
    """
    ymd = _ymd(asof)
    prev = prev_asof or _prev_asof(ymd)
    out: dict[str, Any] = {
        "asof": ymd,
        "prev_asof": prev,
        "fund_in": [],
        "fund_out": [],
        "counts": {"fund_in": 0, "fund_out": 0},
        "fund_ready": False,
        "intent_flag": INTENT_FLAG,
    }
    if not prev:
        out["message"] = "无上一交易日，跳过资金差分"
        return out
    try:
        from deploy import theme_radar as tr
    except Exception as exc:
        out["error"] = str(exc)
        return out

    today_ymd, today_map = tr._load_concept_fund_snapshot(ymd)
    prev_ymd, prev_map = tr._load_concept_fund_snapshot(prev)
    if not today_map or not prev_map:
        out["message"] = f"资金快照不足 today={bool(today_map)} prev={bool(prev_map)}"
        out["fund_asof"] = today_ymd or ""
        out["fund_prev_asof"] = prev_ymd or ""
        return out
    out["fund_ready"] = True
    out["fund_asof"] = today_ymd or ymd
    out["fund_prev_asof"] = prev_ymd or prev

    fund_in: list[dict[str, Any]] = []
    fund_out: list[dict[str, Any]] = []
    for name, cur in today_map.items():
        prev_row = prev_map.get(name)
        if not prev_row:
            # 别名弱匹配
            hit = None
            try:
                hit = tr._match_fund_snap(name, prev_map)
            except Exception:
                hit = None
            prev_row = hit
        if not prev_row:
            continue
        try:
            n1 = float(cur.get("net_inflow"))
            n0 = float(prev_row.get("net_inflow"))
        except (TypeError, ValueError):
            continue
        if not (n1 == n1 and n0 == n0):  # NaN
            continue
        base = {
            "name": name,
            "net_inflow": n1,
            "prev_net_inflow": n0,
            "delta_net": n1 - n0,
            "pct": cur.get("pct"),
            "lead": cur.get("lead_stock") or "",
            "height": None,
        }
        if n0 <= 0 and n1 >= min_abs_net:
            fund_in.append({
                **base,
                "tag": "fund_in",
                "tag_zh": DYN_ZH["fund_in"],
                "reason": f"净流入 {n0/1e8:.2f}亿→{n1/1e8:.2f}亿",
            })
        elif n0 >= min_abs_net and n1 < 0:
            fund_out.append({
                **base,
                "tag": "fund_out",
                "tag_zh": DYN_ZH["fund_out"],
                "reason": f"净流入 {n0/1e8:.2f}亿→{n1/1e8:.2f}亿",
            })

    fund_in.sort(key=lambda x: (-(x.get("net_inflow") or 0), x["name"]))
    fund_out.sort(key=lambda x: ((x.get("net_inflow") or 0), x["name"]))
    fund_in = fund_in[: max(1, top_n)]
    fund_out = fund_out[: max(1, top_n)]
    out["fund_in"] = fund_in
    out["fund_out"] = fund_out
    out["counts"] = {"fund_in": len(fund_in), "fund_out": len(fund_out)}
    return out


def _rows_for_codes(
    codes: list[str],
    digests: dict[str, dict[str, Any]],
    *,
    tag: str,
    theme_meta: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in codes:
        dig = dict(digests.get(c) or digests.get(c[-6:] if len(c) >= 6 else c) or {})
        if not dig:
            dig = {"symbol": c, "code": c[-6:] if len(c) >= 6 else c, "name": "", "theme_name": ""}
        tn = str(dig.get("theme_name") or "").strip()
        meta = theme_meta.get(tn) or {}
        dig["dyn_tag"] = tag
        dig["dyn_tag_zh"] = DYN_ZH.get(tag, tag)
        dig["dyn_reason"] = meta.get("reason") or ""
        rows.append(dig)
    return rows


def ensure_dynamics_tree(store: PoolStore) -> dict[str, str]:
    """变化轴固定池；已存在则复用。"""
    def _ensure(pool_id: str, name: str, parent_id: str | None, *, tags: list[str], desc: str) -> None:
        if store.get(pool_id):
            return
        store.create(
            kind="theme",
            name=name,
            parent_id=parent_id,
            pool_id=pool_id,
            tags=tags,
            desc=desc,
            members=[],
            backtest_cfg={"note": "theme_dynamics_projection", "mode": "equal_weight"},
        )

    # 根池应已由题材树创建；若无则补一个轻量根
    if not store.get(POOL_ROOT):
        _ensure(POOL_ROOT, "题材作战", None, tags=["theme", "root"], desc="题材日池根")
    _ensure(POOL_DYNAMICS, "跨日变化", POOL_ROOT, tags=["theme", "dynamics"], desc="天梯差分+资金翻转")
    _ensure(
        POOL_DYN_RECLAIM, "回流", POOL_DYNAMICS,
        tags=["theme", "dynamics", "reclaim"], desc="曾掉出后重上天梯",
    )
    _ensure(
        POOL_DYN_EXIT, "掉出", POOL_DYNAMICS,
        tags=["theme", "dynamics", "exit"], desc="昨日在榜今日跌出",
    )
    _ensure(
        POOL_DYN_DECAY, "衰减", POOL_DYNAMICS,
        tags=["theme", "dynamics", "decay"], desc="仍在榜但高度/封板明显下滑",
    )
    _ensure(
        POOL_DYN_FUND_IN, "资金回流", POOL_DYNAMICS,
        tags=["theme", "dynamics", "fund_in"], desc="概念净流入由负转正（研究投影）",
    )
    _ensure(
        POOL_DYN_FUND_OUT, "资金转出", POOL_DYNAMICS,
        tags=["theme", "dynamics", "fund_out"], desc="概念净流入由正转负（研究投影）",
    )
    return {
        "dynamics": POOL_DYNAMICS,
        "reclaim": POOL_DYN_RECLAIM,
        "exit": POOL_DYN_EXIT,
        "decay": POOL_DYN_DECAY,
        "fund_in": POOL_DYN_FUND_IN,
        "fund_out": POOL_DYN_FUND_OUT,
    }


def build_theme_trail(
    theme_name: str,
    *,
    asof: str | None = None,
    days: int = 10,
) -> dict[str, Any]:
    """单题材近 N 日：天梯是否在榜/高度/封板 + 概念净流入。

    供变化轴点题材查看轨迹；缺资金日标 fund_ready=false。
    """
    name = str(theme_name or "").strip()
    ymd = _ymd(asof) if asof else (list_day_asofs()[-1] if list_day_asofs() else "")
    out: dict[str, Any] = {
        "ok": True,
        "theme_name": name,
        "asof": ymd,
        "days": max(1, min(int(days or 10), 40)),
        "points": [],
        "intent_flag": INTENT_FLAG,
    }
    if not name or not ymd:
        out["ok"] = False
        out["error"] = "缺少 theme_name 或 asof"
        return out

    asofs = list_day_asofs()
    window = [d for d in asofs if d <= ymd][-out["days"] :]
    if ymd not in window and ymd:
        # 当日快照可能刚写
        window = (window + [ymd])[-out["days"] :]

    fund_hist: dict[str, dict[str, dict]] = {}
    try:
        from deploy import theme_radar as tr

        fund_hist = tr._load_concept_fund_history() or {}
    except Exception as exc:
        out["fund_error"] = str(exc)
        tr = None  # type: ignore

    points: list[dict[str, Any]] = []
    for d in window:
        snap = load_day_snapshot(d) or {}
        concepts = _concept_map(snap.get("concepts") or [])
        hit_name = None
        row = None
        if name in concepts:
            hit_name, row = name, concepts[name]
        else:
            for cn, crow in concepts.items():
                if _theme_hit(cn, {name}) or _theme_hit(name, {cn}):
                    hit_name, row = cn, crow
                    break
        on_ladder = row is not None
        net = None
        pct = None
        fund_hit = None
        day_fund = fund_hist.get(d) or {}
        if day_fund:
            try:
                if tr is not None:
                    fund_hit = tr._match_fund_snap(name, day_fund)
                else:
                    fund_hit = day_fund.get(name)
                if fund_hit:
                    fields = tr._extract_fund_fields(fund_hit) if tr is not None else {
                        "net_inflow": fund_hit.get("net_inflow"),
                        "pct": fund_hit.get("pct"),
                    }
                    net = fields.get("net_inflow")
                    pct = fields.get("pct")
            except Exception:
                pass
        if row and row.get("net_inflow") is not None and net is None:
            net = row.get("net_inflow")
        if row and row.get("pct") is not None and pct is None:
            pct = row.get("pct")
        points.append({
            "asof": d,
            "on_ladder": on_ladder,
            "ladder_name": hit_name,
            "height": (row or {}).get("height"),
            "seal": (row or {}).get("seal"),
            "count": (row or {}).get("count"),
            "net_inflow": net,
            "pct": pct,
            "fund_ready": bool(day_fund),
        })

    out["points"] = points
    # 摘要：最近在榜天数、净流入末值与拐点
    on_n = sum(1 for p in points if p.get("on_ladder"))
    nets = [p.get("net_inflow") for p in points if p.get("net_inflow") is not None]
    out["summary"] = {
        "ladder_days": on_n,
        "span": len(points),
        "last_net_inflow": nets[-1] if nets else None,
        "last_on_ladder": bool(points[-1]["on_ladder"]) if points else False,
        "net_turn": None,
    }
    if len(nets) >= 2:
        if nets[-2] is not None and nets[-1] is not None:
            if nets[-2] <= 0 < nets[-1]:
                out["summary"]["net_turn"] = "fund_in"
            elif nets[-2] > 0 >= nets[-1]:
                out["summary"]["net_turn"] = "fund_out"
    return out


def project_theme_dynamics(
    store: PoolStore,
    *,
    asof: str,
    lookback: int = 10,
    concepts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """按选中日投影变化轴（天梯差分 + 资金翻转），单次 apply_patches。"""
    ymd = _ymd(asof)
    ensure_dynamics_tree(store)
    dyn = classify_theme_dynamics(asof=ymd, today_concepts=concepts, lookback=lookback)
    fund = classify_fund_dynamics(asof=ymd, prev_asof=dyn.get("prev_asof"))
    dyn["fund"] = fund
    counts = dict(dyn.get("counts") or {})
    counts.update(fund.get("counts") or {})
    dyn["counts"] = counts

    today_snap = load_day_snapshot(ymd)
    prev = dyn.get("prev_asof")
    prev_snap = load_day_snapshot(prev) if prev else None
    today_dig = _digest_index_from_snap(today_snap)
    # 若当日快照尚无 digest（刚 sync 未落盘前），从根池取
    if not today_dig:
        root = store.get(POOL_ROOT) or {}
        resolved = root.get("resolved") or {}
        for k, v in (resolved.get("stock_digest") or {}).items():
            if isinstance(v, dict):
                today_dig[str(k)] = v
        for row in resolved.get("member_rows") or []:
            if isinstance(row, dict) and row.get("code"):
                today_dig.setdefault(str(row["code"]), row)
    prev_dig = _digest_index_from_snap(prev_snap)

    reclaim_meta = {r["name"]: r for r in dyn["reclaim"]}
    exit_meta = {r["name"]: r for r in dyn["exit"]}
    decay_meta = {r["name"]: r for r in dyn["decay"]}
    fund_in_meta = {r["name"]: r for r in fund.get("fund_in") or []}
    fund_out_meta = {r["name"]: r for r in fund.get("fund_out") or []}

    reclaim_codes = _codes_for_themes(today_dig, set(reclaim_meta))
    decay_codes = _codes_for_themes(today_dig, set(decay_meta))
    exit_codes = _codes_for_themes(prev_dig, set(exit_meta))
    fund_in_codes = _codes_for_themes(today_dig, set(fund_in_meta))
    fund_out_codes = _codes_for_themes(today_dig, set(fund_out_meta))

    def _patch(
        pid: str,
        codes: list[str],
        tag: str,
        theme_meta: dict[str, dict[str, Any]],
        digests: dict,
        *,
        sort_key: str = "height",
    ) -> dict[str, Any]:
        members = normalize_codes(codes)
        rows = _rows_for_codes(members, digests, tag=tag, theme_meta=theme_meta)

        def _rank(item: tuple[str, dict[str, Any]]) -> tuple:
            meta = item[1] or {}
            if sort_key == "net_inflow":
                return (-abs(float(meta.get("net_inflow") or 0)), item[0])
            if sort_key == "prev_height":
                return (-(meta.get("prev_height") or meta.get("height") or 0), item[0])
            return (-(meta.get("height") or 0), item[0])

        top = sorted(((t, theme_meta[t]) for t in theme_meta), key=_rank)[:8]
        return {
            "id": pid,
            "members": members,
            "resolved": {
                "members": members,
                "member_rows": rows,
                "top_themes": [
                    {
                        "theme_name": t,
                        "n": sum(
                            1 for r in rows
                            if _theme_hit(str(r.get("theme_name") or ""), {t})
                        ),
                        "tag": tag,
                        "tag_zh": DYN_ZH.get(tag, tag),
                        "reason": (meta or {}).get("reason"),
                        "height": (meta or {}).get("height"),
                        "net_inflow": (meta or {}).get("net_inflow"),
                        "prev_net_inflow": (meta or {}).get("prev_net_inflow"),
                    }
                    for t, meta in top
                ],
                "theme_events": list(theme_meta.values())[:20],
                "n": len(members),
                "dyn_tag": tag,
                "dyn_tag_zh": DYN_ZH.get(tag, tag),
                "asof": ymd,
                "prev_asof": dyn.get("prev_asof"),
                "ts": int(time.time()),
                "intent_flag": INTENT_FLAG,
            },
        }

    all_codes = normalize_codes(
        reclaim_codes + exit_codes + decay_codes + fund_in_codes + fund_out_codes
    )
    patches = [
        _patch(POOL_DYN_RECLAIM, reclaim_codes, "reclaim", reclaim_meta, today_dig),
        _patch(POOL_DYN_EXIT, exit_codes, "exit", exit_meta, prev_dig),
        _patch(POOL_DYN_DECAY, decay_codes, "decay", decay_meta, today_dig, sort_key="prev_height"),
        _patch(POOL_DYN_FUND_IN, fund_in_codes, "fund_in", fund_in_meta, today_dig, sort_key="net_inflow"),
        _patch(POOL_DYN_FUND_OUT, fund_out_codes, "fund_out", fund_out_meta, today_dig, sort_key="net_inflow"),
        {
            "id": POOL_DYNAMICS,
            "members": all_codes,
            "resolved": {
                "members": all_codes,
                "n": len(all_codes),
                "counts": counts,
                "asof": ymd,
                "prev_asof": dyn.get("prev_asof"),
                "lookback_n": dyn.get("lookback_n"),
                "fund_ready": fund.get("fund_ready"),
                "fund_asof": fund.get("fund_asof"),
                "ts": int(time.time()),
                "intent_flag": INTENT_FLAG,
                "disclaimer": "跨日变化=天梯差分+概念净流入翻转；研究投影≠买卖建议",
            },
        },
    ]
    store.apply_patches(patches)

    # 根池挂变化摘要，便于总览
    try:
        root = store.get(POOL_ROOT) or {}
        resolved = dict(root.get("resolved") or {})
        resolved["dynamics"] = {
            "asof": ymd,
            "prev_asof": dyn.get("prev_asof"),
            "counts": counts,
            "reclaim": [r["name"] for r in dyn["reclaim"][:8]],
            "exit": [r["name"] for r in dyn["exit"][:8]],
            "decay": [r["name"] for r in dyn["decay"][:8]],
            "fund_in": [r["name"] for r in (fund.get("fund_in") or [])[:8]],
            "fund_out": [r["name"] for r in (fund.get("fund_out") or [])[:8]],
            "fund_ready": fund.get("fund_ready"),
            "intent_flag": INTENT_FLAG,
        }
        store.set_runtime(POOL_ROOT, resolved=resolved)
    except Exception:
        logger.debug("attach dynamics summary to root failed", exc_info=True)

    dyn["pool_ids"] = ensure_dynamics_tree(store)
    dyn["n_stocks"] = {
        "reclaim": len(reclaim_codes),
        "exit": len(exit_codes),
        "decay": len(decay_codes),
        "fund_in": len(fund_in_codes),
        "fund_out": len(fund_out_codes),
    }
    return dyn


__all__ = [
    "DYN_ZH",
    "POOL_DYNAMICS",
    "POOL_DYN_DECAY",
    "POOL_DYN_EXIT",
    "POOL_DYN_FUND_IN",
    "POOL_DYN_FUND_OUT",
    "POOL_DYN_RECLAIM",
    "build_theme_trail",
    "classify_fund_dynamics",
    "classify_theme_dynamics",
    "ensure_dynamics_tree",
    "list_day_asofs",
    "project_theme_dynamics",
]
