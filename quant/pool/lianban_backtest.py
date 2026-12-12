"""从每日连板天梯导入回测池（根宇宙 + 按日子池）。

补全成员明细，并计算连板收盘价距今涨跌/整跌幅度。研究用途；≠买卖建议。
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any

from quant.pool.store import PoolStore, _norm_code as market_code, normalize_codes

logger = logging.getLogger(__name__)

ROOT_ID = "bt_lianban_2w"
ROOT_NAME = "近2周连板宇宙"


def _ymd(d8: str) -> str:
    d = str(d8).replace("-", "")
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(d8)[:10]


def _day_pool_id(ymd: str) -> str:
    return "bt_lianban_" + str(ymd).replace("-", "")[:8]


def _norm6(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:].zfill(6) if digits else ""


def collect_lianban_window(
    *,
    days: int = 14,
    asof: str | None = None,
) -> dict[str, Any]:
    """收集近 N 个自然日内有天梯文件的交易日及其成员（含完整天梯行）。"""
    from deploy.theme_radar import list_ladder_dates, load_stock_ladder

    end = (
        datetime.strptime(str(asof)[:10], "%Y-%m-%d").date()
        if asof
        else datetime.now().date()
    )
    start = end - timedelta(days=max(1, int(days)))
    dated = list_ladder_dates(limit=80)
    days_out: list[dict[str, Any]] = []
    union: list[str] = []
    seen: set[str] = set()

    for d8 in dated:
        ymd = _ymd(d8)
        try:
            dt = datetime.strptime(ymd, "%Y-%m-%d").date()
        except ValueError:
            continue
        if dt < start or dt > end:
            continue
        stocks = load_stock_ladder(d8, fallback_latest=False) or []
        codes = normalize_codes([s.get("code") for s in stocks if s.get("code")])
        if not codes:
            continue
        for c in codes:
            if c not in seen:
                seen.add(c)
                union.append(c)
        days_out.append({
            "date": ymd,
            "d8": d8,
            "codes": codes,
            "stocks": stocks,
            "n": len(codes),
            "max_lbts": max((int(s.get("lbts") or 0) for s in stocks), default=0),
        })

    days_out.sort(key=lambda x: x["date"])
    return {
        "start": days_out[0]["date"] if days_out else start.isoformat(),
        "end": days_out[-1]["date"] if days_out else end.isoformat(),
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "days": days_out,
        "union": union,
        "n_days": len(days_out),
        "n_union": len(union),
    }


def _fetch_post_board_metrics(
    codes: list[str],
    *,
    board_date: str,
    end_date: str | None = None,
    board_closes: dict[str, float] | None = None,
    workers: int = 16,
) -> dict[str, dict[str, Any]]:
    """StockDB：连板日收盘 → 最新，得到距今幅度与路径最低整跌。"""
    from quant.data.providers.stockdb_local import read_stockdb_bars

    end = end_date or datetime.now().strftime("%Y-%m-%d")
    board_closes = board_closes or {}
    uniq = normalize_codes(codes)
    out: dict[str, dict[str, Any]] = {}

    def _one(sym: str) -> tuple[str, dict[str, Any] | None]:
        dig = _norm6(sym)
        try:
            bars = read_stockdb_bars(
                dig, frequency="1d", start=board_date, end=end, fq="qfq",
            )
        except Exception:
            logger.debug("stockdb fail %s", dig, exc_info=True)
            return sym, None
        if not bars:
            return sym, None
        by_date = {str(b.get("date") or "")[:10]: b for b in bars}
        board = by_date.get(board_date[:10])
        board_close = None
        if board and board.get("close"):
            try:
                board_close = float(board["close"])
            except (TypeError, ValueError):
                board_close = None
        if board_close is None or board_close <= 0:
            bc = board_closes.get(sym) or board_closes.get(dig)
            if bc:
                try:
                    board_close = float(bc)
                except (TypeError, ValueError):
                    board_close = None
        last = bars[-1]
        try:
            last_close = float(last.get("close") or 0)
        except (TypeError, ValueError):
            last_close = 0.0
        if not board_close or board_close <= 0 or last_close <= 0:
            return sym, {
                "last_close": last_close or None,
                "last_date": str(last.get("date") or "")[:10],
                "name": last.get("name") or "",
            }
        # 连板日之后（含当日）路径
        path_closes: list[float] = []
        for b in bars:
            d = str(b.get("date") or "")[:10]
            if d < board_date[:10]:
                continue
            try:
                c = float(b.get("close") or 0)
            except (TypeError, ValueError):
                continue
            if c > 0:
                path_closes.append(c)
        if not path_closes:
            path_closes = [last_close]
        since_pct = (last_close / board_close - 1.0) * 100.0
        # 整跌：相对连板收的路径最低点跌幅（≤0）
        trough = min(path_closes)
        dump_pct = (trough / board_close - 1.0) * 100.0
        return sym, {
            "board_close": round(board_close, 4),
            "last_close": round(last_close, 4),
            "last_date": str(last.get("date") or "")[:10],
            "since_pct": round(since_pct, 2),
            "dump_pct": round(dump_pct, 2),
            "name": last.get("name") or "",
        }

    with ThreadPoolExecutor(max_workers=max(4, min(workers, 24))) as ex:
        futs = [ex.submit(_one, c) for c in uniq]
        for fut in as_completed(futs):
            sym, payload = fut.result()
            if payload:
                out[sym] = payload
                dig = _norm6(sym)
                if dig:
                    out[dig] = payload
    return out


def _stock_row_to_member(
    s: dict[str, Any],
    *,
    metrics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    code6 = _norm6(s.get("code") or "")
    sym = market_code(code6) if code6 else ""
    m = (metrics or {}).get(sym) or (metrics or {}).get(code6) or {}
    name = str(s.get("name") or m.get("name") or "")
    board_close = s.get("close")
    try:
        board_close_f = float(board_close) if board_close not in (None, "") else None
    except (TypeError, ValueError):
        board_close_f = None
    if board_close_f is None and m.get("board_close") is not None:
        board_close_f = float(m["board_close"])
    theme = str(s.get("theme") or s.get("theme_name") or "").strip()
    try:
        pct = float(s["pct_chg"]) if s.get("pct_chg") not in (None, "") else None
    except (TypeError, ValueError):
        pct = None
    board_date = str(s.get("date") or m.get("board_date") or "").strip()[:10]
    since = m.get("since_pct")
    row = {
        "code": code6,
        "symbol": sym,
        "name": name,
        "theme_name": theme,
        "lbts": int(s.get("lbts") or 0) or None,
        "pct_chg": None if pct is None else round(pct, 2),
        "board_close": board_close_f,
        "board_date": board_date or None,
        # 进入该连板日池：进入日=连板日，进入价=连板收，至今涨跌=今日/进入价-1
        "entered_at": board_date or None,
        "entry_date": board_date or None,
        "entry_close": board_close_f,
        "last_close": m.get("last_close"),
        "last_date": m.get("last_date"),
        "since_pct": since,
        "since_entry_pct": since,
        "dump_pct": m.get("dump_pct"),
        "amount_wan": s.get("amount_wan"),
        "turnover_pct": s.get("turnover_pct"),
        "first_zt_time": s.get("first_zt_time") or "",
        "board_type": s.get("board_type") or s.get("board") or "",
        "date": s.get("date") or "",
    }
    return row


def build_member_rows_for_day(
    stocks: list[dict[str, Any]],
    *,
    board_date: str,
    end_date: str | None = None,
    enrich_metrics: bool = True,
) -> list[dict[str, Any]]:
    codes = normalize_codes([s.get("code") for s in stocks if s.get("code")])
    board_closes: dict[str, float] = {}
    for s in stocks:
        code6 = _norm6(s.get("code") or "")
        sym = market_code(code6) if code6 else ""
        try:
            c = float(s.get("close") or 0)
        except (TypeError, ValueError):
            c = 0.0
        if c > 0 and sym:
            board_closes[sym] = c
            board_closes[code6] = c
    metrics: dict[str, dict[str, Any]] = {}
    if enrich_metrics and codes:
        metrics = _fetch_post_board_metrics(
            codes,
            board_date=board_date,
            end_date=end_date,
            board_closes=board_closes,
        )
    rows = []
    for s in stocks:
        if not _norm6(s.get("code") or ""):
            continue
        payload = dict(s)
        if not payload.get("date"):
            payload["date"] = board_date
        rows.append(_stock_row_to_member(payload, metrics=metrics))
    # 按板数、整跌幅度排序：高板优先，同板按整跌更狠的靠前
    rows.sort(
        key=lambda r: (
            -(r.get("lbts") or 0),
            r.get("dump_pct") if r.get("dump_pct") is not None else 0.0,
            r.get("symbol") or "",
        ),
    )
    return rows


def import_lianban_backtest_pools(
    store: PoolStore,
    *,
    days: int = 14,
    asof: str | None = None,
    root_id: str = ROOT_ID,
    replace_days: bool = True,
    enrich_metrics: bool = True,
) -> dict[str, Any]:
    """导入：根池=近2周并集；子池=每日连板（含明细与距今/整跌幅度）。"""
    payload = collect_lianban_window(days=days, asof=asof)
    day_rows = payload["days"]
    union = payload["union"]
    if not day_rows:
        raise ValueError("近2周无可用连板天梯文件")

    start, end = payload["start"], payload["end"]
    asof_end = datetime.now().strftime("%Y-%m-%d")
    cfg = {
        "start": start,
        "end": end,
        "cash": 100000,
        "fee_rate": 0.0003,
        "slippage_rate": 0.001,
        "mode": "equal_weight",
        "note": "lianban_2w_import",
    }

    root = store.get(root_id)
    if root is None:
        root = store.create(
            kind="backtest",
            name=ROOT_NAME,
            pool_id=root_id,
            members=union,
            desc=f"近{days}日连板并集 · {start}～{end} · 研究≠买卖",
            tags=["lianban", "backtest", "2w"],
            backtest_cfg=cfg,
        )
    else:
        root = store.update(root_id, {
            "name": ROOT_NAME,
            "members": union,
            "desc": f"近{days}日连板并集 · {start}～{end} · 研究≠买卖",
            "backtest_cfg": {**(root.get("backtest_cfg") or {}), **cfg},
        })

    # 根池：合并各日最新明细（同票保留更高板 / 更近日期）
    root_by_code: dict[str, dict[str, Any]] = {}
    created: list[str] = []
    updated: list[str] = []
    day_counts: dict[str, int] = {}

    for row in day_rows:
        ymd = row["date"]
        pid = _day_pool_id(ymd)
        codes = row["codes"]
        stocks = row.get("stocks") or []
        member_rows = build_member_rows_for_day(
            stocks,
            board_date=ymd,
            end_date=asof_end,
            enrich_metrics=enrich_metrics,
        )
        day_counts[ymd] = len(member_rows)
        for mr in member_rows:
            sym = mr.get("symbol") or ""
            if not sym:
                continue
            prev = root_by_code.get(sym)
            # 根池保留窗口内「最近一次连板」明细（距今/整跌相对该日）
            if prev is None or ymd >= str(prev.get("board_date") or ""):
                root_by_code[sym] = dict(mr)
                root_by_code[sym]["board_date"] = ymd

        day_cfg = {
            **cfg,
            "start": ymd,
            "end": ymd,
            "note": f"lianban_day_{ymd}",
        }
        filters = [{"type": "codes", "codes": codes}]
        existing = store.get(pid)
        name = f"连板 {ymd}"
        desc = (
            f"当日连板 {len(member_rows)} 只 · 最高{row['max_lbts']}板"
            f" · 含距今/整跌幅度"
        )
        if existing is None:
            store.create(
                kind="backtest",
                name=name,
                pool_id=pid,
                parent_id=root_id,
                members=codes,
                filters=filters,
                desc=desc,
                tags=["lianban", "backtest", "day", ymd],
                backtest_cfg=day_cfg,
            )
            created.append(pid)
        else:
            if replace_days or existing.get("parent_id") == root_id:
                store.update(pid, {
                    "name": name,
                    "parent_id": root_id,
                    "members": codes,
                    "filters": filters,
                    "desc": desc,
                    "backtest_cfg": {**(existing.get("backtest_cfg") or {}), **day_cfg},
                })
                updated.append(pid)
        store.set_runtime(
            pid,
            resolved={
                "members": codes,
                "member_rows": member_rows,
                "n": len(member_rows),
                "ts": int(time.time()),
                "source": "lianban_ladder",
                "date": ymd,
                "max_lbts": row["max_lbts"],
                "asof_end": asof_end,
            },
        )

    root_rows = sorted(
        root_by_code.values(),
        key=lambda r: (
            -(r.get("lbts") or 0),
            r.get("dump_pct") if r.get("dump_pct") is not None else 0.0,
            r.get("symbol") or "",
        ),
    )
    store.set_runtime(
        root_id,
        resolved={
            "members": union,
            "member_rows": root_rows,
            "n": len(union),
            "ts": int(time.time()),
            "source": "lianban_ladder",
            "start": start,
            "end": end,
            "n_days": len(day_rows),
            "asof_end": asof_end,
        },
    )

    return {
        "ok": True,
        "root_id": root_id,
        "start": start,
        "end": end,
        "n_days": len(day_rows),
        "n_union": len(union),
        "day_counts": day_counts,
        "created": created,
        "updated": updated,
        "asof_end": asof_end,
        "root": store.get(root_id),
    }


__all__ = [
    "ROOT_ID",
    "ROOT_NAME",
    "build_member_rows_for_day",
    "collect_lianban_window",
    "import_lianban_backtest_pools",
]
