"""个股行为分析（独立模块）：主力行为优先，不含八维档案。

推断≠真实主力意图，≠买卖建议。
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

_CODE_RE = re.compile(r"^\d{6}$")
VERSION = "stock_analysis_v1"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_code(code: str) -> str:
    digits = "".join(c for c in str(code or "") if c.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def build_stock_analysis(
    code: str,
    *,
    app: Any = None,
    include_micro: bool = False,
    bars_by_tf: dict[str, list[dict[str, Any]]] | None = None,
    fund_rows: list[dict[str, Any]] | None = None,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """行为优先个股分析契约。

    Parameters
    ----------
    bars_by_tf / fund_rows:
        可选注入（单测/回放）；缺省走 StockDB。
    include_micro:
        True 时懒加载微观层（单票）；批量路径禁开。
    """
    code6 = _norm_code(code)
    if not _CODE_RE.match(code6):
        return {"ok": False, "error": "code 须为 6 位数字", "version": VERSION}

    analyzed_at = _now_iso()
    name = ""
    market = ""
    theme_ctx: dict[str, Any] = {}
    # 官方方式2：确保本地 stockdb.exe 已起（失败不抛；注入 bars 时跳过）
    if bars_by_tf is None:
        try:
            from quant.data.providers.stockdb_local import resolve_stockdb_home
            from scripts.stockdb_supervisor import ensure_stockdb_running

            home = str(resolve_stockdb_home(stockdb_home))
            ensure_stockdb_running(home, "127.0.0.1", 7899, wait_seconds=8.0)
        except Exception:
            logger.debug("stockdb supervise skipped", exc_info=True)

    try:
        from quant.services.stock_dossier import (
            _load_theme_base,
            load_main_force_theme_context,
        )

        theme = _load_theme_base(code6)
        name = str(theme.get("name") or "")
        market = str(theme.get("market") or "")
        theme_ctx = load_main_force_theme_context(code6, app=app)
    except Exception:
        logger.debug("stock_analysis theme context failed", exc_info=True)
        theme_ctx = {"code": code6}

    try:
        from quant.analysis.main_force_behavior import analyze_main_force_behavior

        main_force = analyze_main_force_behavior(
            code6,
            bars_by_tf=bars_by_tf,
            fund_rows=fund_rows,
            context=theme_ctx,
            stockdb_home=stockdb_home,
            include_micro=include_micro,
        )
    except Exception as exc:
        logger.exception("stock_analysis main_force failed code=%s", code6)
        main_force = {
            "ok": False,
            "status": "empty",
            "error": str(exc),
            "primary_behavior": "观望",
            "intent_flag": "NOT_REAL_INTENT",
            "layers": {},
        }

    ok = bool(main_force.get("ok"))

    # 名称：主题库 → 注入日K → 本地原生日k（官方字段含 name）
    if not name:
        for bar in (bars_by_tf or {}).get("1d") or []:
            if bar.get("name"):
                name = str(bar["name"])
                break
    if not name and bars_by_tf is None and ok:
        try:
            from quant.data.providers.stockdb_local import read_day_bars_native

            recent = read_day_bars_native(
                code6, start=None, end="N", limit=1, home=stockdb_home,
            )
            if recent and recent[-1].get("name"):
                name = str(recent[-1]["name"])
        except Exception:
            logger.debug("stock_analysis name from stockdb failed", exc_info=True)
    return {
        "ok": ok,
        "code": code6,
        "asof": analyzed_at[:10],
        "analyzed_at": analyzed_at,
        "version": VERSION,
        "engine_version": main_force.get("version"),
        "rule_version": main_force.get("rule_version"),
        "intent_flag": main_force.get("intent_flag") or "NOT_REAL_INTENT",
        "disclaimer": (
            "个股行为分析为研究推断，≠真实主力意图，≠买卖建议；"
            "行情取自本地 StockDB（D:\\数据库\\stockdb / 方式2），非远程批量。"
        ),
        "data_source": "stockdb_local",
        "profile": {
            "code": code6,
            "name": name,
            "market": market,
        },
        "theme_context": {
            "theme_heat": theme_ctx.get("theme_heat"),
            "theme_fund_flow": theme_ctx.get("theme_fund_flow"),
            "board_rank_pct": theme_ctx.get("board_rank_pct"),
            "theme_summary": theme_ctx.get("theme_summary"),
        },
        "main_force": main_force,
        "primary_behavior": main_force.get("primary_behavior"),
        "confidence": main_force.get("confidence"),
        "summary": main_force.get("summary"),
        "layers": main_force.get("layers") or {},
        "trajectory": main_force.get("trajectory") or {},
        "adjustments": main_force.get("adjustments") or [],
        "preflight": main_force.get("preflight"),
        "include_micro": bool(include_micro),
    }


__all__ = [
    "VERSION",
    "build_stock_analysis",
]
