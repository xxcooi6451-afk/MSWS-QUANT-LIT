"""个股路由：/api/stocks/{code}/profile|research|analysis|factors|risk。"""
from __future__ import annotations

import logging
import re
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)

_CODE_RE = re.compile(r"^\d{6}$")
_ACTIONS = ("profile", "research", "analysis", "factors", "risk")


def _parse_stock_path(path: str) -> tuple[str, str] | None:
    """返回 (code, action)。"""
    if not path.startswith("/api/stocks/"):
        return None
    rest = path[len("/api/stocks/") :].strip("/")
    if not rest or "/" not in rest:
        return None
    code, action = rest.split("/", 1)
    action = action.strip("/").split("/")[0]
    code = "".join(c for c in code if c.isdigit())[-6:]
    if action not in _ACTIONS:
        return None
    return code, action


def handle_stocks_get(handler, path: str, url) -> bool:
    parsed = _parse_stock_path(path)
    if not parsed:
        return False
    code, action = parsed
    if not _CODE_RE.match(code):
        handler._json({"ok": False, "error": "code 须为 6 位数字"}, 400)
        return True

    q = parse_qs(url.query)
    deep = str((q.get("deep") or ["0"])[0]).lower() in ("1", "true", "yes")
    include_micro = str((q.get("include_micro") or ["0"])[0]).lower() in (
        "1", "true", "yes",
    )

    def bars_fn(sym: str):
        # 复用研究路由：约 1 年日线（TDX 优先）
        if hasattr(handler, "_fetch_research_bars"):
            return handler._fetch_research_bars(sym)
        if hasattr(handler, "_load_bars_tdx_first"):
            from datetime import date, timedelta

            end = date.today()
            start = end - timedelta(days=365)
            return handler._load_bars_tdx_first(
                sym, start.isoformat(), end.isoformat(),
            )
        return []

    try:
        from quant.services.stock_dossier import (
            build_stock_dossier,
            build_stock_profile,
        )

        app = handler._runtime() if hasattr(handler, "_runtime") else None
        if action == "profile":
            payload = build_stock_profile(code, bars_fn=bars_fn, app=app)
            handler._json(payload)
            return True
        if action == "analysis":
            from quant.services.stock_analysis import build_stock_analysis

            payload = build_stock_analysis(
                code, app=app, include_micro=include_micro,
            )
            handler._json(payload)
            return True
        if action == "research":
            payload = build_stock_dossier(
                code, bars_fn=bars_fn, app=app, deep_research=deep,
            )
            handler._json(payload)
            return True
        if action == "factors":
            payload = build_stock_dossier(code, bars_fn=bars_fn, app=app)
            tech = (payload.get("dimensions") or {}).get("technical") or {}
            handler._json({
                "ok": bool(payload.get("ok")),
                "code": code,
                "asof": payload.get("asof"),
                "factors": tech.get("factors") or {},
                "structure_hints": tech.get("structure_hints") or {},
                "version": tech.get("version"),
                "disclaimer": payload.get("disclaimer"),
            })
            return True
        if action == "risk":
            payload = build_stock_dossier(code, bars_fn=bars_fn, app=app)
            risk = (payload.get("dimensions") or {}).get("risk") or {}
            profile = payload.get("profile") or {}
            handler._json({
                "ok": bool(payload.get("ok")),
                "code": code,
                "asof": payload.get("asof"),
                "research_status": profile.get("research_status"),
                "risk": risk,
                "disclaimer": payload.get("disclaimer"),
            })
            return True
    except Exception:
        logger.exception("stocks %s failed code=%s", action, code)
        handler._json({"ok": False, "error": "internal_error"}, 500)
        return True
    return False
