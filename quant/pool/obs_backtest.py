"""回测区持续观测池：每日二板/三板涨停累加；N突破从二板池筛选。

研究用途；≠买卖建议（NOT_REAL_INTENT）。
- bt_obs_root         持续观测根
- bt_obs_erban        每日二板涨停（天梯 lbts==2）累加
- bt_obs_sanban       每日三板涨停（天梯 lbts==3）累加
- bt_obs_n_break_zt   二板观测 ∩（N突破触发 ∪ 老鸭头突破）派生
进入日锁定首次入池日；二板/三板日更只追加；N池每次整表重筛。
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any

from quant.pool.member_stats import refresh_pool_member_stats, sync_roster
from quant.pool.store import PoolStore, normalize_codes
from quant.pool.theme_monitor import (
    POOL_DUCK_BREAK,
    POOL_N_TRIGGER,
)

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = "obs_backtest_v1"

ROOT_ID = "bt_obs_root"
POOL_ERBAN = "bt_obs_erban"
POOL_SANBAN = "bt_obs_sanban"
POOL_N_BREAK_ZT = "bt_obs_n_break_zt"

POOL_META = {
    ROOT_ID: {
        "name": "持续观测",
        "desc": "二板/三板涨停 + N型突破涨停 · 累加入池 · 研究≠买卖",
        "tags": ["backtest", "obs", "root"],
        "parent_id": None,
    },
    POOL_ERBAN: {
        "name": "二板涨停观测",
        "desc": "每日天梯二板涨停累加 · 首次入池日锁定 · NOT_REAL_INTENT",
        "tags": ["backtest", "obs", "erban", "lb2"],
        "parent_id": ROOT_ID,
    },
    POOL_SANBAN: {
        "name": "三板涨停观测",
        "desc": "每日天梯三板涨停累加 · 首次入池日锁定 · NOT_REAL_INTENT",
        "tags": ["backtest", "obs", "sanban", "lb3"],
        "parent_id": ROOT_ID,
    },
    POOL_N_BREAK_ZT: {
        "name": "N突破涨停观测",
        "desc": "从二板涨停观测池筛选 · N型/老鸭头突破 · 首次入池日锁定 · NOT_REAL_INTENT",
        "tags": ["backtest", "obs", "n_break", "erban_filter"],
        "parent_id": ROOT_ID,
    },
}


def _ymd(value: Any) -> str:
    s = str(value or "").strip().replace("/", "-")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        d = digits[:8]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return ""


def _norm6(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:].zfill(6) if digits else ""


def _code_keys(raw: Any) -> list[str]:
    keys: list[str] = []
    normed = normalize_codes([raw])
    if normed:
        keys.append(normed[0])
    d6 = _norm6(raw)
    if d6 and d6 not in keys:
        keys.append(d6)
    return keys


def ensure_obs_tree(store: PoolStore) -> dict[str, str]:
    """确保持续观测根与子池存在（kind=backtest，不进连板专用树）。"""
    for pid, meta in POOL_META.items():
        if store.get(pid):
            continue
        store.create(
            kind="backtest",
            name=meta["name"],
            pool_id=pid,
            parent_id=meta["parent_id"],
            members=[],
            desc=meta["desc"],
            tags=list(meta["tags"]),
            backtest_cfg={
                "mode": "equal_weight",
                "note": "obs_backtest_cumulative",
                "cash": 100000,
            },
        )
    return {
        "root": ROOT_ID,
        "erban": POOL_ERBAN,
        "sanban": POOL_SANBAN,
        "n_break_zt": POOL_N_BREAK_ZT,
    }


def _ladder_days(*, days: int, asof: str | None) -> list[dict[str, Any]]:
    from deploy.theme_radar import list_ladder_dates, load_stock_ladder

    end = (
        datetime.strptime(str(asof)[:10], "%Y-%m-%d").date()
        if asof
        else datetime.now().date()
    )
    start = end - timedelta(days=max(1, int(days)))
    out: list[dict[str, Any]] = []
    for d8 in list_ladder_dates(limit=80) or []:
        ymd = _ymd(d8)
        try:
            dt = datetime.strptime(ymd, "%Y-%m-%d").date()
        except ValueError:
            continue
        if dt < start or dt > end:
            continue
        stocks = load_stock_ladder(d8, fallback_latest=False) or []
        if not stocks:
            continue
        out.append({"date": ymd, "d8": d8, "stocks": stocks})
    out.sort(key=lambda x: x["date"])
    return out


def _lb_rows_for_day(
    stocks: list[dict[str, Any]],
    ymd: str,
    *,
    lbts: int,
    lane: str,
    enrich_metrics: bool = False,
) -> list[dict[str, Any]]:
    """天梯指定板数涨停 → 观测行（进入价=天梯收盘）。"""
    from quant.pool.lianban_backtest import build_member_rows_for_day

    want = int(lbts)
    filtered = [s for s in stocks if int(s.get("lbts") or 0) == want]
    if not filtered:
        return []
    rows = build_member_rows_for_day(
        filtered, board_date=ymd, end_date=None, enrich_metrics=enrich_metrics,
    )
    for r in rows:
        r["obs_lane"] = lane
        r["obs_source"] = f"ladder_lb{want}"
        r["intent_flag"] = INTENT_FLAG
    return rows


def _erban_rows_for_day(
    stocks: list[dict[str, Any]],
    ymd: str,
    *,
    enrich_metrics: bool = False,
) -> list[dict[str, Any]]:
    return _lb_rows_for_day(
        stocks, ymd, lbts=2, lane="erban", enrich_metrics=enrich_metrics,
    )


def _sanban_rows_for_day(
    stocks: list[dict[str, Any]],
    ymd: str,
    *,
    enrich_metrics: bool = False,
) -> list[dict[str, Any]]:
    return _lb_rows_for_day(
        stocks, ymd, lbts=3, lane="sanban", enrich_metrics=enrich_metrics,
    )


def _n_break_monitor_index(store: PoolStore) -> dict[str, dict[str, Any]]:
    """N型突破触发 + 老鸭头突破 → code 键索引。"""
    idx: dict[str, dict[str, Any]] = {}
    for pid in (POOL_N_TRIGGER, POOL_DUCK_BREAK):
        p = store.get(pid) or {}
        rows = list(((p.get("resolved") or {}).get("member_rows") or []))
        if not rows:
            for c in normalize_codes(p.get("members") or []):
                rows.append({
                    "symbol": c,
                    "code": c,
                    "pattern": "n_trigger" if pid == POOL_N_TRIGGER else "duck_break",
                })
        for r in rows:
            if not isinstance(r, dict):
                continue
            mon = dict(r)
            if not mon.get("pattern"):
                mon["pattern"] = (
                    "n_trigger" if pid == POOL_N_TRIGGER else "duck_break"
                )
            for key in _code_keys(mon.get("symbol") or mon.get("code")):
                # 同票多形态时优先保留 n_trigger
                prev = idx.get(key)
                if prev and prev.get("pattern") == "n_trigger" and mon.get("pattern") != "n_trigger":
                    continue
                idx[key] = mon
    return idx


def _n_break_rows_from_erban(store: PoolStore) -> list[dict[str, Any]]:
    """从二板涨停观测池筛选：成员 ∩（N突破触发 ∪ 老鸭头突破）。"""
    erban = store.get(POOL_ERBAN) or {}
    erban_rows = list(((erban.get("resolved") or {}).get("member_rows") or []))
    if not erban_rows:
        for c in normalize_codes(erban.get("members") or []):
            erban_rows.append({"symbol": c, "code": c, "lbts": 2})

    mon_idx = _n_break_monitor_index(store)
    if not mon_idx:
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for base in erban_rows:
        if not isinstance(base, dict):
            continue
        codes = normalize_codes([base.get("symbol") or base.get("code")])
        if not codes:
            continue
        primary = codes[0]
        if primary in seen:
            continue
        mon = None
        for key in _code_keys(primary):
            if key in mon_idx:
                mon = mon_idx[key]
                break
        if not mon:
            continue
        seen.add(primary)
        row = dict(base)
        row["code"] = primary
        row["symbol"] = primary
        row["obs_lane"] = "n_break_zt"
        row["obs_source"] = "erban_x_n_break"
        row["pattern"] = mon.get("pattern") or "n_trigger"
        row["stage"] = mon.get("stage")
        row["confidence"] = mon.get("confidence")
        row["intent_flag"] = INTENT_FLAG
        if mon.get("theme_ctx"):
            row["theme_ctx"] = mon["theme_ctx"]
        if mon.get("chan"):
            row["chan"] = mon["chan"]
        # 进入日沿用二板观测首次入池日
        ent = _ymd(row.get("entered_at") or row.get("entry_date") or row.get("board_date"))
        if ent:
            row["entered_at"] = ent
            row["entry_date"] = ent
        if row.get("entry_close") is None:
            row["entry_close"] = row.get("board_close")
        out.append(row)

    out.sort(
        key=lambda r: (
            -(float(r.get("confidence") or 0)),
            str(r.get("entered_at") or ""),
            str(r.get("symbol") or ""),
        ),
    )
    return out


def _replace_obs_pool(
    store: PoolStore,
    pool_id: str,
    rows: list[dict[str, Any]],
    *,
    asof: str,
) -> dict[str, Any]:
    """整表替换观测池成员（用于「从二板筛选」这类派生池）。"""
    pool = store.get(pool_id)
    if not pool:
        raise ValueError(f"池不存在: {pool_id}")

    uniq: dict[str, dict[str, Any]] = {}
    for r in rows:
        codes = normalize_codes([r.get("symbol") or r.get("code")])
        if not codes:
            continue
        uniq[codes[0]] = dict(r)
    members = list(uniq.keys())
    ordered = sorted(
        uniq.values(),
        key=lambda r: (
            str(r.get("entered_at") or ""),
            str(r.get("symbol") or ""),
        ),
        reverse=True,
    )
    meta = POOL_META.get(pool_id) or {}
    store.update(pool_id, {
        "name": meta.get("name") or pool.get("name"),
        "members": members,
        "desc": (
            f"{meta.get('desc') or pool.get('desc') or ''} · "
            f"筛选{len(members)}只 · asof {asof}"
        )[:240],
    })
    roster = sync_roster({}, members, asof=asof)
    for code, row in uniq.items():
        ent = _ymd(row.get("entered_at")) or asof
        slot = {
            "entered_at": ent,
            "entry_close": row.get("entry_close") or row.get("board_close"),
            "name": row.get("name") or None,
        }
        roster[code] = {k: v for k, v in slot.items() if v is not None}

    store.set_runtime(
        pool_id,
        resolved={
            "members": members,
            "member_rows": ordered,
            "n": len(members),
            "n_new": len(members),
            "ts": int(time.time()),
            "source": VERSION,
            "asof": asof,
            "intent_flag": INTENT_FLAG,
            "derived_from": POOL_ERBAN,
        },
        roster=roster,
    )
    return {"id": pool_id, "n": len(members), "n_new": len(members)}


def _merge_cumulative(
    store: PoolStore,
    pool_id: str,
    new_rows: list[dict[str, Any]],
    *,
    asof: str,
) -> dict[str, Any]:
    """累加：已有票保留首次进入；新票追加。"""
    pool = store.get(pool_id)
    if not pool:
        raise ValueError(f"池不存在: {pool_id}")

    old_rows = list(((pool.get("resolved") or {}).get("member_rows") or []))
    by_code: dict[str, dict[str, Any]] = {}
    for r in old_rows:
        if not isinstance(r, dict):
            continue
        for key in _code_keys(r.get("symbol") or r.get("code")):
            by_code.setdefault(key, dict(r))

    n_new = 0
    for r in new_rows:
        keys = _code_keys(r.get("symbol") or r.get("code"))
        if not keys:
            continue
        primary = keys[0]
        exists = None
        for k in keys:
            if k in by_code:
                exists = by_code[k]
                break
        if exists is not None:
            # 已观测：仅刷新最新价/至今涨跌，不改进入日
            merged = dict(exists)
            for fld in ("last_close", "last_date", "since_pct", "since_entry_pct", "dump_pct", "name"):
                if r.get(fld) is not None:
                    merged[fld] = r[fld]
            for k in keys:
                by_code[k] = merged
            continue
        row = dict(r)
        row["entered_at"] = _ymd(row.get("entered_at") or row.get("board_date")) or asof
        row["entry_date"] = row["entered_at"]
        if row.get("entry_close") is None:
            row["entry_close"] = row.get("board_close")
        by_code[primary] = row
        for k in keys[1:]:
            by_code.setdefault(k, row)
        n_new += 1

    # 去重：按 normalize 后的 symbol 列表
    uniq: dict[str, dict[str, Any]] = {}
    for r in by_code.values():
        codes = normalize_codes([r.get("symbol") or r.get("code")])
        if not codes:
            continue
        uniq[codes[0]] = r
    members = list(uniq.keys())
    rows = sorted(
        uniq.values(),
        key=lambda r: (
            str(r.get("entered_at") or ""),
            str(r.get("symbol") or ""),
        ),
        reverse=True,
    )

    meta = POOL_META.get(pool_id) or {}
    store.update(pool_id, {
        "name": meta.get("name") or pool.get("name"),
        "members": members,
        "desc": (
            f"{meta.get('desc') or pool.get('desc') or ''} · "
            f"累计{len(members)}只 · 本批新进{n_new} · asof {asof}"
        )[:240],
    })
    roster = sync_roster(pool.get("roster"), members, asof=asof)
    # 用首次进入日覆盖 roster（sync_roster 对新票用 asof；旧票已有 entered_at）
    for code, row in uniq.items():
        ent = _ymd(row.get("entered_at"))
        if not ent:
            continue
        slot = dict(roster.get(code) or {})
        slot["entered_at"] = ent
        if row.get("entry_close") is not None:
            slot["entry_close"] = row["entry_close"]
        if row.get("name"):
            slot["name"] = row["name"]
        roster[code] = slot

    # 注意：此处不算最新价/至今涨跌，勿写 member_stats_asof，留给 refresh_member_stats
    prev_resolved = dict(pool.get("resolved") or {})
    prev_resolved.pop("member_stats_asof", None)
    store.set_runtime(
        pool_id,
        resolved={
            **prev_resolved,
            "members": members,
            "member_rows": rows,
            "n": len(members),
            "n_new": n_new,
            "ts": int(time.time()),
            "source": VERSION,
            "asof": asof,
            "intent_flag": INTENT_FLAG,
        },
        roster=roster,
    )
    return {"id": pool_id, "n": len(members), "n_new": n_new}


def sync_obs_backtest_pools(
    store: PoolStore,
    *,
    days: int = 14,
    asof: str | None = None,
    refresh_stats: bool = True,
) -> dict[str, Any]:
    """扫描近 N 日天梯：二板/三板累加；N突破从二板观测池筛选。"""
    ensure_obs_tree(store)
    day_rows = _ladder_days(days=days, asof=asof)
    if not day_rows:
        raise ValueError("窗口内无可用连板天梯，无法更新观测池")

    erban_added = 0
    sanban_added = 0
    day_stats: list[dict[str, Any]] = []

    for day in day_rows:
        ymd = day["date"]
        stocks = day["stocks"]
        erban = _erban_rows_for_day(stocks, ymd, enrich_metrics=False)
        sanban = _sanban_rows_for_day(stocks, ymd, enrich_metrics=False)

        r1 = _merge_cumulative(store, POOL_ERBAN, erban, asof=ymd) if erban else None
        r_sb = _merge_cumulative(store, POOL_SANBAN, sanban, asof=ymd) if sanban else None
        if r1:
            erban_added += int(r1.get("n_new") or 0)
        if r_sb:
            sanban_added += int(r_sb.get("n_new") or 0)
        day_stats.append({
            "date": ymd,
            "erban": len(erban),
            "sanban": len(sanban),
            "erban_new": (r1 or {}).get("n_new", 0),
            "sanban_new": (r_sb or {}).get("n_new", 0),
        })

    # N突破涨停：从已累加的二板观测池中筛选（∩ 形态监控 N突破/老鸭头突破）
    end = day_rows[-1]["date"]
    start = day_rows[0]["date"]
    n_rows = _n_break_rows_from_erban(store)
    r_n = _replace_obs_pool(store, POOL_N_BREAK_ZT, n_rows, asof=end)
    n_added = int(r_n.get("n_new") or 0)
    for st in day_stats:
        st["n_break_zt"] = n_added if st["date"] == end else 0
        st["n_break_zt_new"] = n_added if st["date"] == end else 0

    # 根池：子池成员并集（展示用）
    erban_p = store.get(POOL_ERBAN) or {}
    sanban_p = store.get(POOL_SANBAN) or {}
    n_p = store.get(POOL_N_BREAK_ZT) or {}
    union = normalize_codes(
        list(erban_p.get("members") or [])
        + list(sanban_p.get("members") or [])
        + list(n_p.get("members") or [])
    )
    store.update(ROOT_ID, {
        "members": union,
        "desc": (
            f"持续观测根 · 二板{len(erban_p.get('members') or [])}"
            f" · 三板{len(sanban_p.get('members') or [])}"
            f" · N突破(自二板筛){len(n_p.get('members') or [])}"
            f" · 窗口{start}～{end} · {INTENT_FLAG}"
        ),
    })
    store.set_runtime(
        ROOT_ID,
        resolved={
            "members": union,
            "n": len(union),
            "asof": end,
            "start": start,
            "end": end,
            "counts": {
                "erban": len(erban_p.get("members") or []),
                "sanban": len(sanban_p.get("members") or []),
                "n_break_zt": len(n_p.get("members") or []),
            },
            "ts": int(time.time()),
            "source": VERSION,
            "intent_flag": INTENT_FLAG,
        },
    )

    if refresh_stats:
        for pid in (POOL_ERBAN, POOL_SANBAN, POOL_N_BREAK_ZT):
            p = store.get(pid)
            if p and p.get("members"):
                try:
                    refresh_pool_member_stats(store, pid, asof=end, force=True)
                except Exception:
                    logger.exception("obs refresh_member_stats failed %s", pid)

    return {
        "ok": True,
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "start": start,
        "end": end,
        "n_days": len(day_rows),
        "erban": {
            "id": POOL_ERBAN,
            "n": len((store.get(POOL_ERBAN) or {}).get("members") or []),
            "n_new_window": erban_added,
        },
        "sanban": {
            "id": POOL_SANBAN,
            "n": len((store.get(POOL_SANBAN) or {}).get("members") or []),
            "n_new_window": sanban_added,
        },
        "n_break_zt": {
            "id": POOL_N_BREAK_ZT,
            "n": len((store.get(POOL_N_BREAK_ZT) or {}).get("members") or []),
            "n_new_window": n_added,
            "derived_from": POOL_ERBAN,
        },
        "day_stats": day_stats,
        "hint": (
            "N突破涨停=二板观测 ∩ 形态监控(N突破/老鸭头突破)；"
            "若为空请先日更形态监控，再点日更观测池"
        ),
    }


__all__ = [
    "ROOT_ID",
    "POOL_ERBAN",
    "POOL_SANBAN",
    "POOL_N_BREAK_ZT",
    "ensure_obs_tree",
    "sync_obs_backtest_pools",
]
