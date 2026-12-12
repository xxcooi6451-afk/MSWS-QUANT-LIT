"""股票池成员：进入日 + 至今涨跌幅（日更研究字段）。

roster 持久在池对象上；每日强制刷新 last_close / since_entry_pct 写入 resolved.member_rows。
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

from quant.pool.store import PoolStore, normalize_codes

logger = logging.getLogger(__name__)

VERSION = "pool_member_stats_v1"


def _today_ymd() -> str:
    return datetime.now(UTC).astimezone().strftime("%Y-%m-%d")


def _ymd(value: Any) -> str:
    s = str(value or "").strip().replace("/", "-")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        d = digits[:8]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return ""


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        v = float(value)
    except (TypeError, ValueError):
        return None
    else:
        return v if v == v else None


def resolve_asof(asof: str | None = None) -> str:
    """优先用天梯最近交易日，否则本地日历日。"""
    ymd = _ymd(asof) if asof else ""
    if ymd:
        return ymd
    try:
        from deploy.theme_radar import _ymd as ladder_ymd
        from deploy.theme_radar import list_ladder_dates

        dates = list_ladder_dates(limit=5) or []
        if dates:
            return ladder_ymd(dates[-1])
    except Exception:
        logger.debug("ladder asof fallback", exc_info=True)
    return _today_ymd()


def _code_keys(raw: Any) -> list[str]:
    """归一化键：优先市场前缀码，并附 6 位数字便于兼容旧 roster。"""
    normed = normalize_codes([raw])
    keys: list[str] = []
    if normed:
        keys.append(normed[0])
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    if len(digits) >= 6:
        d6 = digits[-6:].zfill(6)
        if d6 not in keys:
            keys.append(d6)
    return keys


def sync_roster(
    roster: dict[str, Any] | None,
    members: list[str],
    *,
    asof: str | None = None,
) -> dict[str, dict[str, Any]]:
    """按当前成员集合同步 roster：新进写入 entered_at，退出剔除。"""
    day = resolve_asof(asof)
    codes = normalize_codes(members)
    prev: dict[str, dict[str, Any]] = {}
    for k, v in (roster or {}).items():
        if not isinstance(v, dict):
            continue
        row = dict(v)
        for key in _code_keys(k):
            prev.setdefault(key, row)
    out: dict[str, dict[str, Any]] = {}
    for code in codes:
        old = prev.get(code) or {}
        if not old:
            for key in _code_keys(code):
                if key in prev:
                    old = prev[key]
                    break
        entered = _ymd(old.get("entered_at") or old.get("entry_date")) or day
        row = {
            "entered_at": entered,
            "entry_close": _f(old.get("entry_close")),
            "last_close": _f(old.get("last_close")),
            "since_entry_pct": _f(old.get("since_entry_pct")),
            "name": str(old.get("name") or "") or None,
            "refreshed_at": old.get("refreshed_at"),
        }
        out[code] = {k: v for k, v in row.items() if v is not None}
        if "entry_close" in row and row["entry_close"] is None:
            out[code].pop("entry_close", None)
    return out


def _close_map(code: str, *, home: str | None = None) -> tuple[dict[str, float], str]:
    """返回 date→close 与最新名称。

    优先本地通达信 vipdoc（批量日更可接受）；StockDB 过慢仅作回退。
    """
    closes: dict[str, float] = {}
    name = ""

    def _ingest(bars: list) -> None:
        nonlocal name
        for b in bars or []:
            d = _ymd(b.get("date") or b.get("datetime"))
            c = _f(b.get("close"))
            if d and c is not None and c > 0:
                closes[d] = c
            if not name and b.get("name"):
                name = str(b["name"])

    try:
        from datetime import datetime, timedelta

        from quant.data.providers.tdx_local import read_day_bars as read_tdx_day_bars

        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=160)).strftime("%Y-%m-%d")
        _ingest(read_tdx_day_bars(code, start, end) or [])
    except Exception:
        logger.debug("tdx close_map fail %s", code, exc_info=True)

    if len(closes) < 2:
        try:
            from quant.data.providers.stockdb_local import read_day_bars_native

            _ingest(
                read_day_bars_native(code, start=None, end="N", limit=80, home=home) or []
            )
        except Exception:
            logger.debug("stockdb close_map fail %s", code, exc_info=True)

    return closes, name


def _entry_close(closes: dict[str, float], entered_at: str) -> float | None:
    if not closes:
        return None
    if entered_at in closes:
        return closes[entered_at]
    # 进入日若非交易日/缺 bar：取 entered_at 当日或之后第一根
    for d in sorted(closes):
        if d >= entered_at:
            return closes[d]
    return None


def _since_pct(entry: float | None, last: float | None) -> float | None:
    if entry is None or last is None or entry <= 0:
        return None
    return round((last / entry - 1.0) * 100.0, 2)


def _pool_board_day(pool: dict[str, Any], resolved: dict[str, Any]) -> str:
    """连板日池 / 带 date 的投影：进入日锚点优先用池自身交易日。"""
    for key in ("date", "asof", "board_date"):
        y = _ymd(resolved.get(key) or pool.get(key))
        if y:
            return y
    pid = str(pool.get("id") or "")
    if pid.startswith("bt_lianban_"):
        digits = "".join(ch for ch in pid if ch.isdigit())
        if len(digits) >= 8:
            d = digits[:8]
            return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return ""


def _is_monitor_pool(pool: dict[str, Any]) -> bool:
    pid = str(pool.get("id") or "")
    tags = pool.get("tags") or []
    if pid.startswith("theme_mon") or pid == "theme_monitor":
        return True
    if "n_pattern" in tags or "monitor" in tags:
        return True
    resolved = pool.get("resolved") or {}
    return str(resolved.get("data_domain") or "") == "n_pattern"


# 题材池禁止残留的 N 型字段
_STRIP_FROM_THEME = (
    "pattern", "stage", "confidence", "pivots", "evidence",
    "leg_pct", "pullback_pct", "vol_shrink_ratio",
    "pattern_anchor_date", "pattern_anchor_price", "since_anchor_pct",
    "theme_ctx", "rule_version",
)
# 监控池禁止扁平题材投影字段（题材只在 theme_ctx）
_STRIP_FROM_MONITOR = (
    "lane", "lane_zh", "stock_role", "stock_role_zh",
    "stage_ret", "soft_watch", "lbts", "pct_chg",
)


def _sanitize_row_domain(row: dict[str, Any], *, monitor: bool) -> dict[str, Any]:
    out = dict(row)
    if monitor:
        out["data_domain"] = "n_pattern"
        for k in _STRIP_FROM_MONITOR:
            out.pop(k, None)
        # 勿用题材名冒充监控主键字段；展示用 theme_ctx
        if "theme_name" in out and "theme_ctx" in out:
            out.pop("theme_name", None)
    else:
        out.pop("data_domain", None)
        for k in _STRIP_FROM_THEME:
            out.pop(k, None)
    return out


def refresh_pool_member_stats(
    store: PoolStore,
    pool_id: str,
    *,
    asof: str | None = None,
    force: bool = True,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """刷新单池：进入日收盘价锁定 + 今日收盘价 / 进入价 - 1。

    题材池与 N 型监控池分域：互不写入对方语义字段。
    """
    pool = store.get(pool_id)
    if not pool:
        return {"ok": False, "error": "pool_not_found", "id": pool_id}

    day = resolve_asof(asof)
    members = normalize_codes(pool.get("members") or [])
    if not members:
        return {
            "ok": True,
            "id": pool_id,
            "asof": day,
            "n": 0,
            "skipped": "empty_members",
            "version": VERSION,
        }

    resolved = dict(pool.get("resolved") or {})
    prev_asof = _ymd(resolved.get("member_stats_asof") or pool.get("member_stats_asof"))
    if not force and prev_asof == day and resolved.get("member_rows"):
        return {
            "ok": True,
            "id": pool_id,
            "asof": day,
            "n": len(resolved.get("member_rows") or []),
            "skipped": "already_fresh",
            "version": VERSION,
        }

    monitor = _is_monitor_pool(pool)
    pool_day = _pool_board_day(pool, resolved)
    # roster 进入日：新进用池交易日（连板日池）或刷新 asof
    roster_asof = pool_day or day
    roster = sync_roster(pool.get("roster"), members, asof=roster_asof)
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}

    old_by_code: dict[str, dict[str, Any]] = {}
    for r in resolved.get("member_rows") or []:
        if isinstance(r, dict):
            for key in _code_keys(r.get("code") or r.get("symbol")):
                old_by_code.setdefault(key, r)

    def _price_one(code: str) -> tuple[str, dict[str, float], str, str | None]:
        try:
            closes, bar_name = _close_map(code, home=stockdb_home)
            return code, closes, bar_name, None
        except Exception as exc:
            return code, {}, "", str(exc)

    price_by_code: dict[str, tuple[dict[str, float], str]] = {}
    workers = min(16, max(4, len(members)))
    with ThreadPoolExecutor(max_workers=workers) as pool_exec:
        futs = [pool_exec.submit(_price_one, code) for code in members]
        for fut in as_completed(futs):
            code, closes, bar_name, err = fut.result()
            price_by_code[code] = (closes, bar_name)
            if err:
                errors[code] = err

    for code in members:
        meta = dict(roster.get(code) or {})
        base = {}
        for key in _code_keys(code):
            if key in old_by_code:
                base = dict(old_by_code[key])
                break

        # 进入日：roster 已有 > 旧行 board/entry > 池交易日 > 今日
        # 监控池：不用 pattern_anchor 冒充进入池日
        entered = (
            _ymd(meta.get("entered_at") or meta.get("entry_date"))
            or _ymd(base.get("entered_at") or base.get("entry_date") or base.get("board_date") or base.get("date"))
            or pool_day
            or day
        )
        entry_close = _f(meta.get("entry_close"))
        if entry_close is None:
            entry_close = _f(base.get("entry_close") or base.get("board_close"))

        last_close = None
        name = str(meta.get("name") or base.get("name") or "")
        closes, bar_name = price_by_code.get(code) or ({}, "")
        try:
            if bar_name:
                name = bar_name
            if entry_close is None:
                entry_close = _entry_close(closes, entered)
            if closes:
                last_d = max((d for d in closes if d <= day), default="")
                if not last_d:
                    last_d = max(closes)
                last_close = closes[last_d]
            since = _since_pct(entry_close, last_close)
        except Exception as exc:
            logger.debug("member stats price failed code=%s", code, exc_info=True)
            errors[code] = str(exc)
            since = None

        meta.update({
            "entered_at": entered,
            "entry_close": entry_close,
            "last_close": last_close,
            "since_entry_pct": since,
            "refreshed_at": day,
        })
        if name:
            meta["name"] = name
        roster[code] = {k: v for k, v in meta.items() if v is not None}

        base.update({
            "code": code,
            "symbol": code,
            "name": name or base.get("name") or "",
            "entered_at": entered,
            "entry_date": entered,
            "entry_close": entry_close,
            "last_close": last_close,
            "since_entry_pct": since,
        })
        if monitor:
            # 监控：since_pct 保留形态锚涨跌；池进入涨跌用 since_entry_pct
            if base.get("since_anchor_pct") is None and base.get("pattern_anchor_price") and last_close:
                ap = _f(base.get("pattern_anchor_price"))
                if ap and ap > 0:
                    base["since_anchor_pct"] = _since_pct(ap, last_close)
        else:
            # 题材/普通池：since_pct 与进入池涨跌同源；连板 dump 另计
            if base.get("dump_pct") is None or base.get("since_pct") is None:
                base["since_pct"] = since
        if pool_day and not base.get("board_date"):
            base["board_date"] = pool_day
        if entry_close is not None and base.get("board_close") is None and pool_day:
            base["board_close"] = entry_close
        rows.append(_sanitize_row_domain(base, monitor=monitor))

    rows.sort(key=lambda r: (str(r.get("entered_at") or ""), str(r.get("code") or "")))
    resolved["members"] = members
    resolved["member_rows"] = rows
    resolved["member_stats_asof"] = day
    resolved["member_stats_version"] = VERSION
    resolved["ts"] = int(datetime.now(UTC).timestamp())
    if monitor:
        resolved["data_domain"] = "n_pattern"
    else:
        # 题材池 resolved 去掉误写入的 N 域标记
        if resolved.get("data_domain") == "n_pattern":
            resolved.pop("data_domain", None)
        resolved.pop("rule_version", None)
    if errors:
        resolved["member_stats_errors"] = errors

    store.set_runtime(pool_id, resolved=resolved, roster=roster)
    return {
        "ok": True,
        "id": pool_id,
        "asof": day,
        "n": len(rows),
        "errors": len(errors),
        "version": VERSION,
        "data_domain": "n_pattern" if monitor else "pool",
        "rows": rows,
    }


def refresh_all_member_stats(
    store: PoolStore,
    *,
    asof: str | None = None,
    force: bool = True,
    kinds: tuple[str, ...] | None = None,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """批量日更：默认全部 kind（题材/回测/预测/连板日池）。"""
    day = resolve_asof(asof)
    allow = set(kinds) if kinds else None  # None = 全部
    results = []
    for p in store.list_pools():
        if allow is not None and p.get("kind") not in allow:
            continue
        if not (p.get("members") or []):
            continue
        pid = str(p.get("id") or "")
        try:
            results.append(
                refresh_pool_member_stats(
                    store,
                    pid,
                    asof=day,
                    force=force,
                    stockdb_home=stockdb_home,
                )
            )
        except Exception as exc:
            logger.exception("refresh_all failed pool=%s", pid)
            results.append({"ok": False, "id": pid, "error": str(exc)})
    return {
        "ok": True,
        "asof": day,
        "force": bool(force),
        "n_pools": len(results),
        "results": results,
        "version": VERSION,
    }


__all__ = [
    "VERSION",
    "refresh_all_member_stats",
    "refresh_pool_member_stats",
    "resolve_asof",
    "sync_roster",
]
