"""题材雷达运维告警推送（复用 quant.services.alerting）。

配置（优先级从高到低）：
1. 环境变量 VIBE_THEME_ALERT_WEBHOOK / VIBE_THEME_ALERT_CHANNEL
2. deploy/data/theme_alerts.json
3. 默认仅 console 通道（本地可测、不外发）
"""
from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.services.alerting import (
    AlertManager,
    AlertMessage,
    ConsoleChannel,
    DingTalkChannel,
    FeishuChannel,
    WebhookChannel,
)
from quant.theme.services.monitor import build_monitor_snapshot

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CFG = _ROOT / "deploy" / "data" / "theme_alerts.json"
_HISTORY: list[dict[str, Any]] = []


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


_EXTERNAL_CHANNELS = frozenset({"webhook", "dingtalk", "feishu"})
_PUSH_CONFIRM = "PUSH"


def load_alert_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else Path(
        os.environ.get("VIBE_THEME_ALERT_CONFIG", "").strip() or _DEFAULT_CFG
    )
    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("theme alert config load failed: %s", cfg_path)
    # env overlay
    wh = os.environ.get("VIBE_THEME_ALERT_WEBHOOK", "").strip()
    ch = os.environ.get("VIBE_THEME_ALERT_CHANNEL", "").strip().lower()
    if wh:
        raw["webhook_url"] = wh
        raw.setdefault("channel", ch or "webhook")
    elif ch:
        raw["channel"] = ch
    raw.setdefault("enabled", True)
    raw.setdefault("min_health", "WARN")  # WARN|DEGRADED 才推
    raw.setdefault("dedup_window_seconds", 300)
    raw.setdefault("require_push_confirm", True)  # 外发须 confirm=PUSH
    raw["_config_path"] = str(cfg_path)
    return raw


def _alert_channel_settings(
    cfg: dict[str, Any], issues: list[str], hints: list[str]
) -> tuple[str, str, bool, str]:
    channel = str(cfg.get("channel") or "console").strip().lower()
    url = str(cfg.get("webhook_url") or "").strip()
    if channel not in ("console", *_EXTERNAL_CHANNELS):
        issues.append(f"unknown_channel:{channel}")
        channel = "console"
    external = channel in _EXTERNAL_CHANNELS
    if external and not url:
        issues.append("webhook_url_required_for_external_channel")
    if url and not url.startswith(("http://", "https://")):
        issues.append("webhook_url_must_be_http_s")
    if external and url:
        hints.append("external_push_requires_confirm=PUSH")
    if channel == "console":
        hints.append("console_only_no_external_dispatch")
    readiness = "misconfigured" if issues else ("console_only" if channel == "console" else "ready")
    return channel, url, external, readiness


def _alert_dedup(cfg: dict[str, Any], issues: list[str]) -> int:
    try:
        dedup = int(cfg.get("dedup_window_seconds") or 300)
    except (TypeError, ValueError):
        issues.append("dedup_window_invalid")
        return 300
    if dedup < 0 or dedup > 86400:
        issues.append("dedup_window_out_of_range")
        return 300
    return dedup


def validate_alert_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """生产校准：检查通道/Webhook/阈值，不发送。"""
    cfg = dict(cfg or load_alert_config())
    issues: list[str] = []
    hints: list[str] = []
    channel, url, external, readiness = _alert_channel_settings(cfg, issues, hints)

    min_health = str(cfg.get("min_health") or "WARN").upper()
    if min_health not in ("OK", "WARN", "DEGRADED"):
        issues.append(f"bad_min_health:{min_health}")
        min_health = "WARN"

    dedup = _alert_dedup(cfg, issues)

    return {
        "ok": len(issues) == 0,
        "readiness": readiness,
        "enabled": bool(cfg.get("enabled", True)),
        "channel": channel,
        "external": external,
        "webhook_configured": bool(url),
        "webhook_url_redacted": _redact_url(url) if url else "",
        "min_health": min_health,
        "dedup_window_seconds": dedup,
        "require_push_confirm": bool(cfg.get("require_push_confirm", True)),
        "issues": issues,
        "hints": hints,
        "config_path": str(cfg.get("_config_path") or ""),
        "env_overlay": {
            "VIBE_THEME_ALERT_WEBHOOK": bool(
                os.environ.get("VIBE_THEME_ALERT_WEBHOOK", "").strip()
            ),
            "VIBE_THEME_ALERT_CHANNEL": bool(
                os.environ.get("VIBE_THEME_ALERT_CHANNEL", "").strip()
            ),
        },
        "rule_version": "theme-alert-calibrate-2026.12",
    }


def _redact_url(url: str) -> str:
    u = str(url)
    if len(u) <= 16:
        return "***"
    return u[:12] + "…" + u[-4:]


def _build_channels(cfg: dict[str, Any]) -> list[Any]:
    channel = str(cfg.get("channel") or "console").lower()
    channels: list[Any] = []
    # 始终保留 console 便于本地审计
    channels.append(ConsoleChannel(min_severity="info"))
    url = str(cfg.get("webhook_url") or "").strip()
    if channel == "webhook" and url:
        channels.append(WebhookChannel(url, min_severity="warning"))
    elif channel == "dingtalk" and url:
        channels.append(DingTalkChannel(url, min_severity="warning"))
    elif channel == "feishu" and url:
        channels.append(FeishuChannel(url, min_severity="warning"))
    return channels


def evaluate_theme_alerts(
    snapshot: dict[str, Any] | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> list[AlertMessage]:
    """根据监控快照生成告警消息（不发送）。"""
    del cfg
    snap = snapshot or build_monitor_snapshot(limit=40)
    health = str(snap.get("health") or "OK")
    messages: list[AlertMessage] = []
    if health == "OK":
        return messages
    sev = "critical" if health == "DEGRADED" else "warning"
    fail_n = int(snap.get("fail_n") or 0)
    warn_n = int(snap.get("quality_warn_n") or 0)
    body = (
        f"题材雷达监控健康={health}\n"
        f"runs={snap.get('n_runs')} fail={fail_n} quality_warn={warn_n}\n"
        f"by_status={snap.get('by_status')}\n"
        f"by_pipeline={snap.get('by_pipeline')}"
    )
    messages.append(
        AlertMessage(
            title=f"[题材雷达] 运维健康 {health}",
            body=body,
            severity=sev,
            key=f"theme_monitor:{health}:{fail_n}",
            source="theme_radar_v2",
            metadata={
                "health": health,
                "fail_n": fail_n,
                "quality_warn_n": warn_n,
                "recent_runs": (snap.get("recent_runs") or [])[:5],
            },
        )
    )
    # 近期失败 run 单独告警
    for r in snap.get("recent_runs") or []:
        st = str(r.get("status") or "")
        if st not in ("SUCCESS", "RUNNING", ""):
            messages.append(
                AlertMessage(
                    title=f"[题材雷达] run 失败 {r.get('run_id')}",
                    body=f"asof={r.get('asof')} status={st} pipeline={r.get('pipeline')}",
                    severity="warning",
                    key=f"theme_run_fail:{r.get('run_id')}",
                    source="theme_radar_v2",
                    metadata=dict(r),
                )
            )
    return messages


def _deliver_alerts(
    snap: dict[str, Any],
    cfg: dict[str, Any],
    calibration: dict[str, Any],
    force: bool,
    dry_run: bool,
    confirm: str | None,
    messages: list[AlertMessage],
) -> dict[str, Any]:
    min_health = str(calibration.get("min_health") or cfg.get("min_health") or "WARN").upper()
    health = str(snap.get("health") or "OK")
    order = {"OK": 0, "WARN": 1, "DEGRADED": 2}
    if order.get(health, 0) < order.get(min_health, 1) and not force:
        return {
            "ok": True,
            "skipped": True,
            "reason": f"health_{health}_below_{min_health}",
            "health": health,
            "dispatched": [],
            "messages": [],
            "calibration": calibration,
        }
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "health": health,
            "messages": [m.as_dict() for m in messages],
            "dispatched": [],
            "n": len(messages),
            "calibration": calibration,
        }
    if (
        calibration.get("external")
        and bool(cfg.get("require_push_confirm", True))
        and str(confirm or "").strip() != _PUSH_CONFIRM
    ):
        return {
            "ok": False,
            "skipped": True,
            "reason": "confirm_required",
            "hint": '外发实推请传 confirm="PUSH"；或先 dry_run=true',
            "calibration": calibration,
            "dispatched": [],
            "messages": [m.as_dict() for m in messages],
            "n": len(messages),
        }
    records = _dispatch_theme_messages(messages, cfg, calibration)
    entry = {
        "at": _now(),
        "health": health,
        "n_messages": len(messages),
        "dispatched": records,
        "channel": calibration.get("channel"),
        "external": bool(calibration.get("external")),
    }
    _HISTORY.insert(0, entry)
    del _HISTORY[50:]
    return {
        "ok": True,
        "health": health,
        "messages": [m.as_dict() for m in messages],
        "dispatched": records,
        "n": len(messages),
        "calibration": calibration,
        "rule_version": "theme-ops-alerts-2026.12",
    }


def _dispatch_theme_messages(
    messages: list[AlertMessage], cfg: dict[str, Any], calibration: dict[str, Any]
) -> list[dict[str, Any]]:
    mgr = AlertManager(
        _build_channels(cfg),
        dedup_window_seconds=int(calibration.get("dedup_window_seconds") or 300),
    )
    return [
        {
            "channel": record.channel,
            "success": record.success,
            "key": message.key,
            "title": message.title,
            "at": _now(),
        }
        for message in messages
        for record in mgr.dispatch_message(message)
    ]


def push_theme_ops_alerts(
    *,
    snapshot: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
    dry_run: bool = False,
    force: bool = False,
    confirm: str | None = None,
) -> dict[str, Any]:
    """评估并推送；dry_run 只返回消息不发送。

    外发通道（webhook/钉钉/飞书）实推须 confirm=PUSH（可用配置关闭 require_push_confirm）。
    """
    cfg = cfg or load_alert_config()
    calibration = validate_alert_config(cfg)
    if not cfg.get("enabled", True) and not force:
        return {
            "ok": True,
            "skipped": True,
            "reason": "alerts_disabled",
            "dispatched": [],
            "messages": [],
            "calibration": calibration,
        }
    if calibration["readiness"] == "misconfigured" and not dry_run:
        return {
            "ok": False,
            "skipped": True,
            "reason": "misconfigured",
            "calibration": calibration,
            "dispatched": [],
            "messages": [],
            "n": 0,
        }

    snap = snapshot or build_monitor_snapshot(limit=40)
    messages = evaluate_theme_alerts(snap, cfg=cfg)
    return _deliver_alerts(snap, cfg, calibration, force, dry_run, confirm, messages)


def list_alert_history(*, limit: int = 20) -> list[dict[str, Any]]:
    return list(_HISTORY[: max(1, min(50, int(limit)))])
