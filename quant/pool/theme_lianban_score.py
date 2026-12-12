"""题材日池 × 连板日池 · 个股交叉评分（研究投影，NOT_REAL_INTENT）。

规则来自 theme_lianban_corr_v1 样本窗结论，精确到连板名单个股：
- 加分：确认池、≥3板、资金回流题材
- 减分：资金转出题材、天梯回流题材、高换手
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from quant.pool.theme_day import _ymd, load_day_snapshot, load_or_sync_theme_day
from quant.pool.theme_dynamics import (
    INTENT_FLAG,
    _theme_hit,
    classify_fund_dynamics,
    classify_theme_dynamics,
)
from quant.pool.theme_lanes import LANE_CONFIRMED

if TYPE_CHECKING:
    from quant.pool.store import PoolStore

logger = logging.getLogger(__name__)

VERSION = "theme_lianban_score_v1"
# 换手过高阈值（%）；相关分析中换手与整跌负相关
TURNOVER_HOT = 20.0

BUCKETS = (
    ("priority", "观察优先"),
    ("confirm", "确认续航"),
    ("fund_penalty", "资金减分"),
    ("hot_turnover", "高换手风险"),
    ("all", "全部连板"),
)


def _code6(value: Any) -> str:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return digits[-6:].zfill(6) if digits else ""


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        v = float(value)
    except (TypeError, ValueError):
        return None
    else:
        return v if v == v else None


def _lianban_rows(store: PoolStore, asof: str) -> list[dict[str, Any]]:
    dig = str(asof).replace("-", "")[:8]
    pid = f"bt_lianban_{dig}"
    pool = store.get(pid)
    if not pool:
        return []
    rows = (pool.get("resolved") or {}).get("member_rows") or []
    return [dict(r) for r in rows if isinstance(r, dict)]


def _digest_by_code(snap: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not snap:
        return out
    root = snap.get("root_resolved") or {}
    for k, v in (root.get("stock_digest") or {}).items():
        if not isinstance(v, dict):
            continue
        c = _code6(v.get("code") or k)
        if c:
            out[c] = v
    for row in root.get("member_rows") or []:
        if not isinstance(row, dict):
            continue
        c = _code6(row.get("code"))
        if c and c not in out:
            out[c] = row
    pools = snap.get("pools") or {}
    for body in pools.values():
        if not isinstance(body, dict):
            continue
        resolved = body.get("resolved") or {}
        for row in resolved.get("member_rows") or []:
            if not isinstance(row, dict):
                continue
            c = _code6(row.get("code"))
            if c and c not in out:
                out[c] = row
    return out


def _hit_theme(theme_name: str, names: set[str]) -> bool:
    tn = str(theme_name or "").strip()
    if not tn or not names:
        return False
    if tn in names:
        return True
    return any(_theme_hit(tn, {x}) for x in names)


def score_row(row: dict[str, Any]) -> dict[str, Any]:
    """对单票打分，返回 score / grade / factors / bucket hints。"""
    score = 0.0
    factors: list[dict[str, Any]] = []
    lane = str(row.get("lane") or "")
    lbts = int(row.get("lbts") or 0)
    turnover = _f(row.get("turnover_pct"))

    if lane == LANE_CONFIRMED:
        score += 2.0
        factors.append({"id": "confirmed", "zh": "确认池", "delta": 2.0, "tone": "plus"})
    if lbts >= 3:
        score += 1.5
        factors.append({"id": "lbts_ge3", "zh": f"{lbts}板", "delta": 1.5, "tone": "plus"})
    elif lbts >= 2:
        score += 0.5
        factors.append({"id": "lbts_ge2", "zh": f"{lbts}板", "delta": 0.5, "tone": "plus"})

    if row.get("fund_in"):
        score += 0.5
        factors.append({"id": "fund_in", "zh": "资金回流", "delta": 0.5, "tone": "plus"})
    if row.get("fund_out"):
        score -= 2.0
        factors.append({"id": "fund_out", "zh": "资金转出", "delta": -2.0, "tone": "minus"})
    if row.get("reclaim"):
        score -= 1.5
        factors.append({"id": "reclaim", "zh": "天梯回流", "delta": -1.5, "tone": "minus"})
    if row.get("decay"):
        factors.append({"id": "decay", "zh": "题材衰减", "delta": 0.0, "tone": "warn"})
    if turnover is not None and turnover >= TURNOVER_HOT:
        score -= 1.0
        factors.append({
            "id": "hot_turnover",
            "zh": f"高换手{turnover:.1f}%",
            "delta": -1.0,
            "tone": "minus",
        })

    if row.get("fund_out") or row.get("reclaim"):
        grade = "D"
        bucket = "fund_penalty"
    elif score >= 2.0:
        grade = "A"
        bucket = "priority"
    elif lane == LANE_CONFIRMED:
        grade = "B"
        bucket = "confirm"
    elif turnover is not None and turnover >= TURNOVER_HOT:
        grade = "C"
        bucket = "hot_turnover"
    else:
        grade = "C"
        bucket = "all"

    bits: list[str] = []
    for f in factors:
        d = f.get("delta") or 0
        if d > 0:
            bits.append(f"{f['zh']}+{d:g}")
        elif d < 0:
            bits.append(f"{f['zh']}{d:g}")
        else:
            bits.append(str(f["zh"]))

    out = dict(row)
    out["score"] = round(score, 2)
    out["grade"] = grade
    out["factors"] = factors
    out["bucket"] = bucket
    out["factor_text"] = " · ".join(bits) or "—"
    return out


def build_theme_lianban_scores(
    store: PoolStore,
    *,
    asof: str,
    ensure_theme: bool = True,
) -> dict[str, Any]:
    """按交易日输出连板个股交叉评分表。"""
    ymd = _ymd(asof)
    if ensure_theme:
        try:
            load_or_sync_theme_day(store, asof=ymd, force=False)
        except Exception:
            logger.exception("ensure theme day for score %s", ymd)

    snap = load_day_snapshot(ymd) or {}
    digests = _digest_by_code(snap)
    dyn = classify_theme_dynamics(asof=ymd, today_concepts=snap.get("concepts"))
    fund = classify_fund_dynamics(asof=ymd, prev_asof=dyn.get("prev_asof"))
    reclaim = {r["name"] for r in dyn.get("reclaim") or []}
    exit_t = {r["name"] for r in dyn.get("exit") or []}
    decay = {r["name"] for r in dyn.get("decay") or []}
    fund_in = {r["name"] for r in (fund.get("fund_in") or [])}
    fund_out = {r["name"] for r in (fund.get("fund_out") or [])}

    lb_rows = _lianban_rows(store, ymd)
    scored: list[dict[str, Any]] = []
    for r in lb_rows:
        code = _code6(r.get("code") or r.get("symbol"))
        td = digests.get(code) or {}
        theme = str(r.get("theme_name") or td.get("theme_name") or "").strip()
        entered = _ymd(
            r.get("entered_at") or r.get("entry_date") or r.get("board_date") or r.get("date") or ymd
        )
        entry_close = _f(r.get("entry_close") if r.get("entry_close") is not None else r.get("board_close"))
        last_close = _f(r.get("last_close"))
        since_entry = _f(r.get("since_entry_pct"))
        if since_entry is None:
            since_entry = _f(r.get("since_pct"))
        if since_entry is None and entry_close and last_close and entry_close > 0:
            since_entry = round((last_close / entry_close - 1.0) * 100.0, 2)
        base = {
            "code": code,
            "symbol": r.get("symbol") or td.get("symbol") or "",
            "name": r.get("name") or td.get("name") or "",
            "theme_name": theme,
            "lbts": int(r.get("lbts") or td.get("lbts") or 0),
            "pct_chg": _f(r.get("pct_chg") if r.get("pct_chg") is not None else td.get("pct_chg")),
            "entered_at": entered,
            "entry_date": entered,
            "entry_close": entry_close,
            "last_close": last_close,
            "since_entry_pct": since_entry,
            "since_pct": since_entry if r.get("since_pct") is None else _f(r.get("since_pct")),
            "dump_pct": _f(r.get("dump_pct")),
            "turnover_pct": _f(r.get("turnover_pct")),
            "amount_wan": _f(r.get("amount_wan")),
            "lane": td.get("lane"),
            "lane_zh": td.get("lane_zh"),
            "stock_role": td.get("stock_role"),
            "stock_role_zh": td.get("stock_role_zh"),
            "in_theme_proj": bool(td),
            "reclaim": _hit_theme(theme, reclaim),
            "exit": _hit_theme(theme, exit_t),
            "decay": _hit_theme(theme, decay),
            "fund_in": _hit_theme(theme, fund_in),
            "fund_out": _hit_theme(theme, fund_out),
            "asof": ymd,
        }
        scored.append(score_row(base))

    scored.sort(
        key=lambda x: (
            -(x.get("score") or 0),
            -(x.get("lbts") or 0),
            str(x.get("code") or ""),
        )
    )

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in BUCKETS}
    for row in scored:
        b = row.get("bucket") or "all"
        if b != "all":
            buckets.setdefault(b, []).append(row)
        buckets["all"].append(row)

    counts = {k: len(v) for k, v in buckets.items()}
    grades = {"A": 0, "B": 0, "C": 0, "D": 0}
    for row in scored:
        g = str(row.get("grade") or "C")
        grades[g] = grades.get(g, 0) + 1

    return {
        "ok": True,
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "asof": ymd,
        "prev_asof": dyn.get("prev_asof"),
        "n": len(scored),
        "lianban_pool_id": f"bt_lianban_{ymd.replace('-', '')}",
        "lianban_ready": bool(lb_rows),
        "theme_ready": bool(snap),
        "fund_ready": bool(fund.get("fund_ready")),
        "counts": counts,
        "grades": grades,
        "buckets": [{"id": k, "name": zh, "n": counts.get(k, 0)} for k, zh in BUCKETS],
        "rows": scored,
        "rule_note": (
            "评分研究投影：确认+2 / ≥3板+1.5 / 资回+0.5 / 资出-2 / 天梯回流-1.5 / "
            f"换手≥{TURNOVER_HOT:g}%-1；≠买卖建议"
        ),
        "disclaimer": "题材×连板交叉评分仅供研究回放，intent_flag=NOT_REAL_INTENT",
    }


__all__ = [
    "BUCKETS",
    "TURNOVER_HOT",
    "VERSION",
    "build_theme_lianban_scores",
    "score_row",
]
