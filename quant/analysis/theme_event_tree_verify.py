"""题材事件树：次日开盘→收盘路径验证。

对事件树节点内成分股，用 asof 收盘 / 次日开盘 / 次日收盘计算：
- open_premium：次日开相对 asof 收
- close_premium：次日收相对 asof 收
- open_to_close：次日开→收（盘中路径）

缺行情显式 missing，不假 PASS。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

BarsFn = Callable[[str, str, str], dict[str, float] | None]
# bars_fn(code, asof_ymd, next_ymd) -> {asof_close, next_open, next_close} | None


def _d8(date: str) -> str:
    return str(date or "").replace("-", "")[:8]


def _ymd(date: str) -> str:
    d = _d8(date)
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(date)[:10]


def _code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _prem(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return round(num / den - 1.0, 6)


def eval_day_path(
    code: str,
    *,
    asof_close: float | None,
    next_open: float | None,
    next_close: float | None,
) -> dict[str, Any]:
    """单票次日路径：开溢价 / 收溢价 / 开→收。"""
    missing_bits: list[str] = []
    if asof_close is None:
        missing_bits.append("asof_close")
    if next_open is None:
        missing_bits.append("next_open")
    if next_close is None:
        missing_bits.append("next_close")
    open_prem = _prem(next_open, asof_close)
    close_prem = _prem(next_close, asof_close)
    otc = _prem(next_close, next_open)
    missing = bool(missing_bits)
    return {
        "code": code,
        "missing": missing,
        "missing_fields": missing_bits,
        "asof_close": asof_close,
        "next_open": next_open,
        "next_close": next_close,
        "open_premium": open_prem,
        "close_premium": close_prem,
        "open_to_close": otc,
        "hit_open": (open_prem is not None and open_prem > 0),
        "hit_close": (close_prem is not None and close_prem > 0),
        "hit_otc": (otc is not None and otc > 0),
    }


def prices_from_bars(
    bars: list[dict[str, Any]] | None,
    *,
    asof_ymd: str,
    next_ymd: str,
) -> dict[str, float] | None:
    """从日线列表抽取 asof 收 / 次日开收。"""
    if not bars:
        return None
    by_date: dict[str, dict[str, Any]] = {}
    for b in bars:
        d = _ymd(str(b.get("date") or ""))
        if d:
            by_date[d] = b
    a = by_date.get(_ymd(asof_ymd))
    n = by_date.get(_ymd(next_ymd))
    if not a and not n:
        return None
    out: dict[str, float] = {}
    ac = _f((a or {}).get("close"))
    no = _f((n or {}).get("open"))
    nc = _f((n or {}).get("close"))
    if ac is not None:
        out["asof_close"] = ac
    if no is not None:
        out["next_open"] = no
    if nc is not None:
        out["next_close"] = nc
    # 次日缺开盘时用收盘兜底标记仍算 missing open
    return out or None


def _avg(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 6) if vals else None


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 4) if n else None


def _agg_stock_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if not r.get("missing")]
    opens = [
        float(r["open_premium"])
        for r in scored
        if r.get("open_premium") is not None
    ]
    closes = [
        float(r["close_premium"])
        for r in scored
        if r.get("close_premium") is not None
    ]
    otcs = [
        float(r["open_to_close"])
        for r in scored
        if r.get("open_to_close") is not None
    ]
    return {
        "n": len(rows),
        "n_scored": len(scored),
        "n_missing": len(rows) - len(scored),
        "avg_open_premium": _avg(opens),
        "avg_close_premium": _avg(closes),
        "avg_open_to_close": _avg(otcs),
        "hit_open_rate": _rate(
            sum(1 for r in scored if r.get("hit_open")), len(scored)
        ),
        "hit_close_rate": _rate(
            sum(1 for r in scored if r.get("hit_close")), len(scored)
        ),
        "hit_otc_rate": _rate(sum(1 for r in scored if r.get("hit_otc")), len(scored)),
    }


def _evaluate_node_stocks(
    stocks: list[dict[str, Any]],
    *,
    limit: int,
    bars_fn: BarsFn,
    asof_ymd: str,
    next_ymd: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stock in stocks[: max(1, int(limit or 8))]:
        code = _code6(stock.get("code"))
        if not code:
            continue
        prices = bars_fn(code, asof_ymd, next_ymd) or {}
        detail = eval_day_path(
            code,
            asof_close=_f(prices.get("asof_close")),
            next_open=_f(prices.get("next_open")),
            next_close=_f(prices.get("next_close")),
        )
        detail["name"] = str(stock.get("name") or "")
        detail["lbts"] = int(stock.get("lbts") or 0)
        rows.append(detail)
    return rows


def _node_summary(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [
        node
        for node in nodes
        if (node.get("verify") or {}).get("n_scored", 0) > 0
    ]
    positive = sum(
        1
        for node in scored
        if ((node.get("verify") or {}).get("avg_open_to_close") or 0) > 0
    )
    return {
        "n_nodes": len(nodes),
        "n_nodes_scored": len(scored),
        "node_otc_pos_rate": _rate(positive, len(scored)),
    }


def verify_event_tree(
    tree: dict[str, Any],
    *,
    next_date: str | None,
    bars_fn: BarsFn | None = None,
    top_n: int = 12,
    stocks_per_node: int = 8,
) -> dict[str, Any]:
    """对事件树 Top 节点做次日开→收验证。"""
    asof = str(tree.get("trade_date") or tree.get("asof") or "")
    if not asof:
        return {
            "ok": False,
            "error": "asof_missing",
            "message": "事件树缺少 trade_date",
        }
    if not next_date:
        return {
            "ok": False,
            "error": "next_date_missing",
            "message": "无下一交易日，无法做开→收验证",
            "asof": _ymd(asof),
        }
    if bars_fn is None:
        return {
            "ok": False,
            "error": "bars_provider_missing",
            "message": "需要本地日线提供者（TDX/白名单源）",
            "asof": _ymd(asof),
            "next_date": _ymd(next_date),
        }

    asof_ymd = _ymd(asof)
    next_ymd = _ymd(next_date)
    nodes_out: list[dict[str, Any]] = []
    all_stock_rows: list[dict[str, Any]] = []

    for node in list(tree.get("nodes") or [])[: max(1, int(top_n or 12))]:
        stock_rows = _evaluate_node_stocks(
            list(node.get("stocks") or []),
            limit=stocks_per_node,
            bars_fn=bars_fn,
            asof_ymd=asof_ymd,
            next_ymd=next_ymd,
        )
        all_stock_rows.extend(stock_rows)
        agg = _agg_stock_rows(stock_rows)
        nodes_out.append(
            {
                "id": node.get("id"),
                "label": node.get("label"),
                "count": node.get("count"),
                "max_lbts": node.get("max_lbts"),
                "verify": {**agg, "stocks": stock_rows},
            }
        )

    summary = _agg_stock_rows(all_stock_rows)
    summary.update(_node_summary(nodes_out))

    status = "done"
    if summary["n_scored"] == 0 and summary["n_missing"] > 0:
        status = "incomplete"

    return {
        "ok": True,
        "status": status,
        "asof": asof_ymd,
        "next_date": next_ymd,
        "metric": "open_to_close",
        "summary": summary,
        "nodes": nodes_out,
    }


__all__ = [
    "BarsFn",
    "eval_day_path",
    "prices_from_bars",
    "verify_event_tree",
]
