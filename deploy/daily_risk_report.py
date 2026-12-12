"""每日风控日报任务：一次性 CLI，供 cron / k8s CronJob 调用（plan 6.3）。

用法：
    python -m deploy.daily_risk_report --returns-csv data/returns.csv \
        --var-limit 0.03 --out logs/risk
    python -m deploy.daily_risk_report --returns-csv data/returns.csv \
        --alert-channel console

输入：CSV，需含一个收益列（默认 ``return``，可用 ``--return-column`` 指定）。
输出：``<out>/YYYYMMDD.json`` + 同名 ``.md``；有**限额越界**时把 breaches 推到
``--alert-channel`` 指定的通道，并以退出码 1 结束（供任务计划判失败）。

通道参数走环境变量，避免把密钥写进命令行：
    webhook/dingtalk/feishu : VIBE_ALERT_WEBHOOK_URL
    telegram               : VIBE_ALERT_TELEGRAM_BOT_TOKEN / _CHAT_ID
    email                  : VIBE_ALERT_SMTP_HOST / _PORT / _USER / _PASSWORD /
                             VIBE_ALERT_EMAIL_FROM / _TO
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from quant.risk.daily_report import (
    build_daily_risk_report,
    write_daily_risk_report,
)
from quant.risk.risk_alerting import dispatch_daily_risk_report
from quant.services.alerting import AlertManager, create_channel

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = _REPO / "logs" / "risk"
_TRANSPORT_CHANNELS = ("webhook", "dingtalk", "feishu", "telegram", "email")


def load_returns_csv(path: str | Path, column: str = "return") -> pd.Series:
    """Read a daily return series from a CSV column."""
    frame = pd.read_csv(path)
    if column not in frame.columns:
        raise ValueError(f"returns CSV must contain a {column!r} column")
    return pd.Series(pd.to_numeric(frame[column], errors="coerce")).dropna()


def _channel_kwargs(name: str, env: Mapping[str, str]) -> dict[str, Any]:
    if name == "console":
        return {}
    if name in ("webhook", "dingtalk", "feishu"):
        return {"url": env.get("VIBE_ALERT_WEBHOOK_URL", "")}
    if name == "telegram":
        return {
            "bot_token": env.get("VIBE_ALERT_TELEGRAM_BOT_TOKEN", ""),
            "chat_id": env.get("VIBE_ALERT_TELEGRAM_CHAT_ID", ""),
        }
    if name == "email":
        recipients = [
            item.strip()
            for item in env.get("VIBE_ALERT_EMAIL_TO", "").split(",")
            if item.strip()
        ]
        return {
            "smtp_host": env.get("VIBE_ALERT_SMTP_HOST", ""),
            "smtp_port": int(env.get("VIBE_ALERT_SMTP_PORT") or 587),
            "username": env.get("VIBE_ALERT_SMTP_USER", ""),
            "password": env.get("VIBE_ALERT_SMTP_PASSWORD", ""),
            "sender": env.get("VIBE_ALERT_EMAIL_FROM", ""),
            "recipients": recipients,
        }
    raise ValueError(f"unknown alert channel: {name!r}")


def build_alert_manager(
    channel_names: Sequence[str] | None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable | None = None,
) -> AlertManager | None:
    """Build an :class:`AlertManager` from channel names (``None`` if empty)."""
    names = [name.strip() for name in (channel_names or []) if name and name.strip()]
    if not names:
        return None
    resolved_env = env if env is not None else os.environ
    channels = []
    for name in names:
        kwargs = _channel_kwargs(name, resolved_env)
        if transport is not None and name in _TRANSPORT_CHANNELS:
            kwargs["transport"] = transport
        channels.append(create_channel(name, **kwargs))
    return AlertManager(channels=channels)


def run_daily_risk_job(
    *,
    returns: pd.Series,
    weights: Mapping[str, float] | None = None,
    portfolio_value: float = 1_000_000.0,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    var_limit: float | None = None,
    turnover: float | None = None,
    out_dir: str | Path = _DEFAULT_OUT,
    channel_names: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    transport: Callable | None = None,
    manager: AlertManager | None = None,
    as_of: str | None = None,
) -> tuple[int, dict]:
    """Build + persist the report and (optionally) dispatch breaches."""
    report = build_daily_risk_report(
        returns,
        weights=weights,
        portfolio_value=portfolio_value,
        confidence_levels=confidence_levels,
        var_limit=var_limit,
        turnover=turnover,
        as_of=as_of,
    )
    out_path = Path(out_dir) / f"{report.as_of.replace('-', '')}.json"
    write_daily_risk_report(report, out_path)

    alerts = manager
    if alerts is None:
        alerts = build_alert_manager(channel_names, env=env, transport=transport)
    dispatched = len(dispatch_daily_risk_report(report, alerts)) if alerts else 0

    doc = report.to_dict()
    doc["report_path"] = str(out_path)
    doc["alert_dispatched"] = dispatched
    return (1 if report.breaches else 0), doc


def _parse_channels(values: Sequence[str] | None) -> list[str]:
    names: list[str] = []
    for value in values or []:
        names.extend(item.strip() for item in value.split(",") if item.strip())
    return names


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="每日风控日报任务")
    parser.add_argument("--returns-csv", required=True, help="收益序列 CSV 路径")
    parser.add_argument("--return-column", default="return", help="收益列名")
    parser.add_argument("--weights", default="", help='持仓权重 JSON,如 {"600519":0.2}')
    parser.add_argument("--portfolio-value", type=float, default=1_000_000.0)
    parser.add_argument("--var-limit", type=float, default=None, help="VaR 限额(小数)")
    parser.add_argument("--turnover", type=float, default=None)
    parser.add_argument("--out", default=_DEFAULT_OUT, help="报告输出目录")
    parser.add_argument(
        "--alert-channel",
        action="append",
        default=[],
        dest="channels",
        help=(
            "告警通道,可重复/逗号分隔: "
            "console/webhook/dingtalk/feishu/telegram/email"
        ),
    )
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args(argv)

    weights = json.loads(args.weights) if args.weights else None
    returns = load_returns_csv(args.returns_csv, args.return_column)
    code, doc = run_daily_risk_job(
        returns=returns,
        weights=weights,
        portfolio_value=args.portfolio_value,
        var_limit=args.var_limit,
        turnover=args.turnover,
        out_dir=args.out,
        channel_names=_parse_channels(args.channels),
        as_of=args.as_of,
    )
    worst_var = max(doc["var"].values(), default=0.0)
    print(
        f"[risk] {doc['as_of']} 组合市值 {doc['portfolio_value']:.0f} · "
        f"年化波动 {doc['annualized_volatility']:.2%} · 最差 VaR {worst_var:.4f}"
    )
    for breach in doc["breaches"]:
        print(f"  BREACH {breach}")
    if doc["alert_dispatched"]:
        print(f"  alerts dispatched: {doc['alert_dispatched']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
