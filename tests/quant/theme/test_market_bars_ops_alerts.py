"""P3 深挖：行情提供器 + 运维告警。"""
from __future__ import annotations

from quant.theme.events.market_bars import (
    MarketBarsProvider,
    apply_quote_fill,
    build_market_bars_provider,
    is_complete,
    prices_from_bars_with_provenance,
)
from quant.theme.services.ops_alerts import (
    evaluate_theme_alerts,
    push_theme_ops_alerts,
    validate_alert_config,
)


def test_prices_provenance_and_quote_fill():
    bars = [
        {"date": "2026-12-03", "open": 10, "close": 10.5},
        {"date": "2026-12-04", "open": 10.8, "close": 11.0},
    ]
    px = prices_from_bars_with_provenance(
        bars, asof_ymd="2026-12-03", next_ymd="2026-12-04", source_tag="tdx"
    )
    assert px["asof_close"] == 10.5
    assert px["provenance"]["asof_close"] == "tdx"
    assert is_complete(px)

    partial = {"asof_close": 10.0, "provenance": {"asof_close": "tdx"}}
    filled, ok = apply_quote_fill(
        partial,
        {"trade_date": "2026-12-04", "open": 10.2, "price": 10.4},
        next_ymd="2026-12-04",
    )
    assert ok is True
    assert filled["next_open"] == 10.2
    assert filled["provenance"]["next_open"] == "realtime_quote"


def test_provider_injectable_chain_and_stats():
    def local(code, start, end):
        assert code == "600519"
        return [{"date": "2026-12-03", "close": 100.0}]

    def online(code, start, end):
        return [
            {"date": "2026-12-03", "close": 100.0},
            {"date": "2026-12-04", "open": 101.0, "close": 102.0},
        ]

    p = build_market_bars_provider(
        source="auto",
        use_defaults=False,
        local_fetcher=local,
        online_fetcher=online,
        quote_prefetch=lambda codes: {},
    )
    # local 仅 asof → auto 应继续 online 补齐次日
    px_auto = p.get_prices("600519", "2026-12-03", "2026-12-04")
    assert is_complete(px_auto)
    assert px_auto["provenance"]["asof_close"] in ("tdx", "online_kline")
    assert px_auto["provenance"]["next_open"] == "online_kline"

    p2 = MarketBarsProvider(
        source="online",
        online_fetcher=online,
        local_fetcher=local,
    )
    px = p2.get_prices("600519", "2026-12-03", "2026-12-04")
    assert is_complete(px)
    fn = p2.as_bars_fn()
    out = fn("600519", "2026-12-03", "2026-12-04")
    assert out["next_close"] == 102.0
    assert fn._event_tree_stats["kline_hits"] >= 1


def test_ops_alerts_dry_run_and_evaluate():
    snap = {
        "health": "DEGRADED",
        "n_runs": 3,
        "fail_n": 1,
        "quality_warn_n": 2,
        "by_status": {"FAILED": 1, "SUCCESS": 2},
        "by_pipeline": {"p2_analyze": 2},
        "recent_runs": [
            {"run_id": "TR-1", "asof": "2026-12-04", "status": "FAILED", "pipeline": "p2"}
        ],
    }
    msgs = evaluate_theme_alerts(snap)
    assert msgs
    assert any("健康" in m.title for m in msgs)
    out = push_theme_ops_alerts(snapshot=snap, dry_run=True, force=True)
    assert out["ok"] is True
    assert out["dry_run"] is True
    assert out["n"] >= 1
    assert out.get("calibration", {}).get("readiness") in (
        "console_only",
        "ready",
        "misconfigured",
    )

    skip = push_theme_ops_alerts(
        snapshot={"health": "OK", "n_runs": 1, "fail_n": 0, "recent_runs": []},
        dry_run=False,
        force=False,
    )
    assert skip.get("skipped") is True


def test_alert_config_calibration_and_external_confirm_gate():
    cal = validate_alert_config(
        {
            "enabled": True,
            "channel": "console",
            "webhook_url": "",
            "min_health": "WARN",
            "dedup_window_seconds": 300,
        }
    )
    assert cal["ok"] is True
    assert cal["readiness"] == "console_only"

    bad = validate_alert_config(
        {
            "enabled": True,
            "channel": "webhook",
            "webhook_url": "",
            "min_health": "WARN",
        }
    )
    assert bad["ok"] is False
    assert bad["readiness"] == "misconfigured"
    assert "webhook_url_required_for_external_channel" in bad["issues"]

    snap = {
        "health": "WARN",
        "n_runs": 1,
        "fail_n": 0,
        "quality_warn_n": 1,
        "recent_runs": [],
        "by_status": {},
        "by_pipeline": {},
    }
    cfg = {
        "enabled": True,
        "channel": "webhook",
        "webhook_url": "https://example.invalid/hook",
        "min_health": "WARN",
        "require_push_confirm": True,
        "dedup_window_seconds": 300,
    }
    blocked = push_theme_ops_alerts(
        snapshot=snap, cfg=cfg, dry_run=False, force=True, confirm=None
    )
    assert blocked.get("skipped") is True
    assert blocked.get("reason") == "confirm_required"

    # dry_run 不要求 confirm
    preview = push_theme_ops_alerts(
        snapshot=snap, cfg=cfg, dry_run=True, force=True
    )
    assert preview.get("dry_run") is True
    assert preview.get("ok") is True
