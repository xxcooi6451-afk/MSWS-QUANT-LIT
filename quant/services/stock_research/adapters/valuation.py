"""估值适配器：优先复用已有估值 run / 基本面 PE·PB；绝不阻塞研究主链。"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _from_fundamentals(fundamentals: dict[str, Any] | None) -> dict[str, Any] | None:
    fund = dict(fundamentals or {})
    pe = _f(fund.get("pe") if fund.get("pe") is not None else fund.get("pe_ratio"))
    pb = _f(fund.get("pb") if fund.get("pb") is not None else fund.get("pb_ratio"))
    if pe is None and pb is None:
        return None
    return {
        "ok": True,
        "method": "fundamentals_basic",
        "pe": pe,
        "pb": pb,
        "roe": _f(fund.get("roe")),
        "summary": {
            "method": "fundamentals_basic",
            "pe": pe,
            "pb": pb,
        },
        "source_module": "research_context.fundamentals",
        "available_time": str(fund.get("report_date") or "")[:10],
        "gap": None,
    }


def _from_recent_run(code: str) -> dict[str, Any] | None:
    try:
        from quant.valuation.store import list_runs, load_run
    except Exception:
        return None
    try:
        for row in list_runs(limit=40):
            if str(row.get("symbol") or "").zfill(6)[-6:] != code:
                continue
            run_id = str(row.get("run_id") or "")
            if not run_id:
                continue
            full = load_run(run_id) or {}
            pe = ((full.get("valuations") or {}).get("PE") or {})
            pe_base = ((pe.get("scenarios") or {}).get("base") or {})
            equity = pe_base.get("equity_value")
            close = (full.get("market") or {}).get("close") or full.get("close")
            gap = None
            try:
                if equity is not None and close not in (None, 0, 0.0):
                    gap = float(equity) / float(close) - 1.0
            except (TypeError, ValueError, ZeroDivisionError):
                gap = None
            return {
                "ok": True,
                "method": "valuation_run",
                "run_id": run_id,
                "pe": _f((full.get("inputs") or {}).get("pe_ratio")),
                "pb": _f((full.get("inputs") or {}).get("pb_ratio")),
                "equity_value": equity,
                "close": close,
                "expectation_gap": ((full.get("reverse") or {}).get("expectation_gap")),
                "upside_vs_close": gap,
                "compute_status": full.get("compute_status") or full.get("status"),
                "summary": {
                    "method": "valuation_run",
                    "run_id": run_id,
                    "equity_value": equity,
                    "upside_vs_close": gap,
                    "compute_status": full.get("compute_status") or full.get("status"),
                },
                "source_module": "quant.valuation.store",
                "available_time": str(
                    full.get("valuation_date") or row.get("valuation_date") or ""
                )[:10],
                "gap": None,
            }
    except Exception:
        logger.debug("valuation recent run lookup failed", exc_info=True)
    return None


def project_valuation(
    symbol: str,
    *,
    fundamentals: dict[str, Any] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """投影估值摘要；全无可用时返回显式缺口。"""
    _ = as_of
    code = _code6(symbol)
    if len(code) != 6:
        return {
            "ok": False,
            "gap": "估值缺失：代码无效",
            "source_module": "valuation.adapter",
            "summary": {},
        }

    from_run = _from_recent_run(code)
    if from_run and from_run.get("ok"):
        return from_run

    from_fund = _from_fundamentals(fundamentals)
    if from_fund and from_fund.get("ok"):
        return from_fund

    return {
        "ok": False,
        "gap": "估值缺失",
        "method": None,
        "summary": {},
        "source_module": "valuation.adapter",
        "available_time": str(as_of or "")[:10],
    }


__all__ = ["project_valuation"]
