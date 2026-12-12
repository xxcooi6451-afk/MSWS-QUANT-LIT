"""Small helpers for theme GET routes."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)


def int_param(query: dict, name: str, default: int) -> int:
    try:
        return int(query.get(name, [default])[0])
    except ValueError:
        return default


def theme_json(handler, label: str, callback) -> bool:
    try:
        handler._json(callback())
    except Exception:
        logger.exception("%s failed", label)
        handler._json({"error": "internal_error"}, 500)
    return True


def serve_persistence_page(handler, url) -> bool:
    query = parse_qs(url.query)
    date = query.get("date", [None])[0]
    n = int_param(query, "n", 30)
    top_n = int_param(query, "top_n", 30)
    calendar_days = int_param(query, "calendar_days", 30)
    if calendar_days <= 0:
        calendar_days = None
    try:
        repo = Path(__file__).resolve().parents[1]
        script = repo / "scripts" / "theme_persistence_page.py"
        spec = importlib.util.spec_from_file_location(
            "theme_persistence_page", script
        )
        if not spec or not spec.loader:
            handler._json({"error": "page_builder_missing"}, 500)
            return True
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        out_path = (
            repo
            / "outputs"
            / "theme_path_vote"
            / "theme_persistence_month.html"
        )
        result = module.write_persistence_page(
            date=date,
            n=n,
            top_n=top_n,
            calendar_days=calendar_days,
            out=str(out_path),
        )
        if not result.get("ok") or not out_path.is_file():
            handler._json({"error": "page_build_failed"}, 500)
            return True
        handler._file(str(out_path))
    except Exception:
        logger.exception("theme persistence page failed")
        handler._json({"error": "internal_error"}, 500)
    return True


def _event_tree_verify(handler, app, url) -> bool:
    query = parse_qs(url.query)
    date = query.get("date", [None])[0]
    source = (query.get("source", ["online"])[0] or "online").strip().lower()
    if source not in ("online", "local", "auto"):
        source = "online"
    top_n = int_param(query, "top_n", 12)
    stocks_n = int_param(query, "stocks_per_node", 8)
    min_node = int_param(query, "min_node", 1)
    return theme_json(
        handler,
        "theme event_tree verify",
        lambda: app.theme_radar.verify_event_tree_next_session(
            date=date,
            top_n=max(1, min(top_n, 30)),
            stocks_per_node=max(1, min(stocks_n, 20)),
            min_node_size=max(1, min_node),
            source=source,
        ),
    )


def _handle_market_get(handler, app, path: str, url) -> bool:
    if path == "/api/theme/radar":
        query = parse_qs(url.query)
        top_n = int_param(query, "top_n", 30)
        date = query.get("date", [None])[0]

        def _radar():
            payload = app.theme_radar.get_theme_radar(top_n=top_n, date=date)
            try:
                from quant.theme.adapters.legacy_adapter import enrich_radar_payload

                return enrich_radar_payload(payload)
            except Exception:
                logger.exception("theme_id enrich skipped")
                return payload

        return theme_json(handler, "theme radar", _radar)
    if path == "/api/theme/lianban":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        return theme_json(
            handler,
            "theme lianban",
            lambda: app.theme_radar.get_lianban_view(date=date),
        )
    if path == "/api/theme/pipeline_v2":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        return theme_json(
            handler,
            "theme pipeline_v2",
            lambda: app.theme_radar.get_pipeline_v2(date=date),
        )
    if path == "/api/theme/event_tree":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        min_node = int_param(query, "min_node", 1)
        return theme_json(
            handler,
            "theme event_tree",
            lambda: app.theme_radar.get_event_tree(
                date=date, min_node_size=min_node
            ),
        )
    if path == "/api/theme/event_tree/verify":
        return _event_tree_verify(handler, app, url)
    if path == "/api/theme/rotation":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        n = int_param(query, "n", 5)
        top_n = int_param(query, "top_n", 30)
        return theme_json(
            handler,
            "theme rotation",
            lambda: app.theme_radar.get_theme_rotation(
                date=date, n=n, top_n_track=top_n
            ),
        )
    if path == "/api/theme/persistence":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        n = int_param(query, "n", 30)
        top_n = int_param(query, "top_n", 30)
        return theme_json(
            handler,
            "theme persistence",
            lambda: app.theme_radar.get_theme_persistence(
                date=date, n=n, top_n=top_n
            ),
        )
    return False


def _handle_verify_get(handler, app, path: str, url) -> bool:
    if path == "/api/theme/verify/list":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        limit = int_param(query, "limit", 50)
        return theme_json(
            handler,
            "theme verify list",
            lambda: app.theme_radar.list_theme_verify(limit=limit, asof=date),
        )
    if path == "/api/theme/verify/stats":
        query = parse_qs(url.query)
        days = int_param(query, "days", 20)
        track = query.get("track", [None])[0] or None
        return theme_json(
            handler,
            "theme verify stats",
            lambda: app.theme_radar.theme_verify_stats(
                limit_days=days, track=track
            ),
        )
    if path == "/api/theme/path_vote":
        query = parse_qs(url.query)
        date = query.get("date", [None])[0]
        mode = query.get("mode", [None])[0]
        try:
            window = (
                int(query.get("w", query.get("window", [None]))[0])
                if (query.get("w") or query.get("window"))
                else None
            )
        except (TypeError, ValueError):
            window = None
        return theme_json(
            handler,
            "theme path_vote",
            lambda: app.theme_radar.get_path_vote(
                date=date, window=window, mode=mode
            ),
        )
    if path == "/api/theme/stock":
        query = parse_qs(url.query)
        code = (query.get("code", [""])[0] or "").strip()
        if not code:
            handler._json({"error": "code 参数必填"}, 400)
            return True
        return theme_json(
            handler,
            "theme stock",
            lambda: app.theme_radar.get_stock_themes(code),
        )
    return False


def handle_theme_get(handler, app, path: str, url) -> bool:
    # V2 只读契约优先匹配
    from deploy.http_theme_v2_routes import handle_theme_v2_get

    if handle_theme_v2_get(handler, app, path, url):
        return True
    if _handle_market_get(handler, app, path, url):
        return True
    if path == "/api/theme/persistence/page":
        return serve_persistence_page(handler, url)
    return _handle_verify_get(handler, app, path, url)
