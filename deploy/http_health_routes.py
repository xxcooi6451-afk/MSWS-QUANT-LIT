"""Health and runtime diagnostics for the Vibe HTTP server."""

from __future__ import annotations

import logging
import os
import shutil
import time
from importlib import import_module
from pathlib import Path


class HealthRouteMixin:
    def _handle_health(self) -> None:
        """Report version, provider availability, auth posture and disk usage."""
        from quant import __version__

        providers = {}
        try:
            from quant.data.registry import get_registry

            reg = get_registry()
            for pid, entry in reg._entries.items():
                breaker = entry.breaker
                providers[pid] = {
                    "state": breaker.state if hasattr(breaker, "state") else "unknown",
                    "enabled": entry.enabled,
                }
        except Exception:
            providers = {"error": "unavailable"}

        try:
            disk = shutil.disk_usage(Path(__file__).resolve().parent.parent)
            disk_pct = round(disk.used / disk.total * 100, 1)
        except Exception:
            disk_pct = -1

        optional_deps: dict[str, bool] = {}
        for name in ("numba", "cvxpy", "fastapi", "uvicorn", "tdxdata"):
            try:
                import_module(name)
                optional_deps[name] = True
            except Exception:
                optional_deps[name] = False

        app = self._runtime()
        auth_disabled = bool(
            getattr(getattr(app, "_AUTH_GUARD", None), "disabled", False)
        )
        if os.environ.get("VIBE_AUTH_DISABLED") == "1":
            auth_disabled = True

        disk_warn = False
        try:
            threshold = float(os.environ.get("VIBE_DISK_WARN_PCT", "90"))
        except ValueError:
            threshold = 90.0
        if disk_pct >= 0 and disk_pct >= threshold:
            disk_warn = True
            logging.getLogger(__name__).warning(
                "[health] disk_used_pct=%.1f >= threshold=%.1f",
                disk_pct,
                threshold,
            )

        self._json(
            {
                "ok": True,
                "ts": int(time.time()),
                "version": __version__,
                "providers": providers,
                "disk_used_pct": disk_pct,
                "disk_warn": disk_warn,
                "auth_disabled": auth_disabled,
                "optional_deps": optional_deps,
            }
        )

    def _handle_stockdb_health(self) -> None:
        """P3：StockDB 只读健康（preflight + stuck 诊断，永不杀进程）。"""
        try:
            from quant.data.providers.stockdb_local import health_check

            payload = health_check()
        except Exception as exc:
            logging.getLogger(__name__).exception("stockdb health failed")
            self._json({"ok": False, "error": str(exc), "ts": int(time.time())})
            return
        payload = dict(payload or {})
        payload.setdefault("ts", int(time.time()))
        self._json(payload)

    def _handle_stockdb_smoke(self) -> None:
        """U0 冒烟：预检 + 样本股多周期覆盖（query code= 可选）。"""
        from urllib.parse import parse_qs, urlparse

        try:
            qs = parse_qs(urlparse(self.path).query)
            code = (qs.get("code") or ["600519"])[0]
            from quant.data.providers.stockdb_local import smoke_stockdb

            payload = smoke_stockdb(code)
        except Exception as exc:
            logging.getLogger(__name__).exception("stockdb smoke failed")
            self._json({"ok": False, "error": str(exc), "ts": int(time.time())})
            return
        payload = dict(payload or {})
        payload.setdefault("ts", int(time.time()))
        self._json(payload)
