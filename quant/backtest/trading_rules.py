"""Effective A-share trading rules disclosed with every backtest (plan 3.5 F3).

Price limits, T+1, fees and lot size decide PnL, but their values live in
scattered defaults (`quant/policies.py`, `quant/execution/fee_model.py`) and a
report never said which ones were in force. :func:`collect_trading_rules`
produces one snapshot with an explicit **source** per field (``run`` / ``config``
/ ``default``), :func:`rules_hash` makes it comparable, and
:func:`render_trading_rules` prints it near the top of the Markdown report.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from quant.execution.fee_model import ASSET_FEE_PRESETS
from quant.policies import PriceLimitPolicy


class PolicyConstants:
    """Board limits as documented by ``quant/policies.py``."""

    STARBOARD_PCT = 0.20
    BSE_PCT = 0.30


def rules_hash(rules: Mapping[str, Any]) -> str:
    """Stable fingerprint of a rules snapshot (sha256 of canonical JSON)."""
    canonical = json.dumps(dict(rules), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _lookup(
    source: Mapping[str, Any], config: Mapping[str, Any], *keys: str
) -> tuple[Any, str | None]:
    """First non-None value for ``keys``, with where it came from."""
    for container, origin in ((source, "run"), (config, "config")):
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            value = container.get(key)
            if value is not None:
                return value, origin
    return None, None


def _price_limit(
    source: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    policy = PriceLimitPolicy()
    override, origin = _lookup(source, config, "price_limit", "price_limit_policy")
    section = {
        "enabled": policy.enabled,
        "upper_pct": policy.upper_limit_pct,
        "lower_pct": policy.lower_limit_pct,
        "star_market_pct": PolicyConstants.STARBOARD_PCT,
        "bse_pct": PolicyConstants.BSE_PCT,
        "source": origin or "default",
    }
    if isinstance(override, Mapping):
        section.update({k: override[k] for k in override if k in section})
    elif override is not None:
        section["enabled"] = bool(override)
    return section


def _t_plus(source: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    override, origin = _lookup(source, config, "enforce_t1", "t_plus", "t1")
    enforce = bool(override) if override is not None else False
    return {"enforce_t1": enforce, "source": origin or "default"}


def _fees(source: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    override, origin = _lookup(source, config, "fee_model", "fee_schedule")
    asset_type = "stock"
    if isinstance(override, Mapping):
        asset_type = str(override.get("asset_type", asset_type))
        schedule = override
    else:
        schedule = {}
    preset = ASSET_FEE_PRESETS.get(asset_type, ASSET_FEE_PRESETS["stock"])
    fee, fee_origin = _lookup(source, config, "fee", "fee_rate", "commission_bps")
    return {
        "asset_type": asset_type,
        "commission_bps": float(
            schedule.get("commission_bps", preset.commission_bps)
        ),
        "min_commission": float(schedule.get("min_commission", preset.min_commission)),
        "stamp_duty_bps": float(schedule.get("stamp_duty_bps", preset.stamp_duty_bps)),
        "stamp_duty_sell_only": True,
        "transfer_fee_bps": float(
            schedule.get("transfer_fee_bps", preset.transfer_fee_bps)
        ),
        "per_lot_fee": float(schedule.get("per_lot_fee", preset.per_lot_fee)),
        "reported_fee": fee,
        "source": origin or fee_origin or "default",
    }


def _lot_size(source: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    override, origin = _lookup(source, config, "lot_size", "board_lot")
    return {
        "shares": int(override) if override is not None else 100,
        "source": origin or "default",
    }


def collect_trading_rules(
    run: Mapping[str, Any] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot the effective A-share rules (with per-field provenance)."""
    source: Mapping[str, Any] = run if isinstance(run, Mapping) else {}
    cfg: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
    return {
        "price_limit": _price_limit(source, cfg),
        "t_plus": _t_plus(source, cfg),
        "fees": _fees(source, cfg),
        "lot_size": _lot_size(source, cfg),
    }


def attach_trading_rules(run: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``run`` carrying the rules snapshot + its hash."""
    enriched = dict(run or {})
    rules = collect_trading_rules(enriched)
    enriched["trading_rules"] = rules
    enriched["trading_rules_hash"] = rules_hash(rules)
    return enriched


def render_trading_rules(rules: Mapping[str, Any]) -> list[str]:
    """Markdown section disclosing the effective rules."""
    price_limit = dict(rules.get("price_limit") or {})
    t_plus = dict(rules.get("t_plus") or {})
    fees = dict(rules.get("fees") or {})
    lot = dict(rules.get("lot_size") or {})

    limit_text = (
        "启用（主板 ±{:.0%} / 创业板·科创板 ±{:.0%} / 北交所 ±{:.0%}）".format(
            float(price_limit.get("upper_pct", 0.10)),
            float(price_limit.get("star_market_pct", 0.20)),
            float(price_limit.get("bse_pct", 0.30)),
        )
        if price_limit.get("enabled", True)
        else "**未启用**"
    )
    t1_text = (
        "强制（当日买入不可卖出）"
        if t_plus.get("enforce_t1")
        else "**未强制（当日买入可卖）**"
    )
    lines = [
        "",
        "## 交易规则口径",
        "",
        "| 规则 | 生效值 | 来源 |",
        "|---|---|---|",
        f"| 涨跌停 | {limit_text} | {price_limit.get('source', 'default')} |",
        f"| T+1 | {t1_text} | {t_plus.get('source', 'default')} |",
        "| 佣金 | {} bps（最低 {} 元） | {} |".format(
            fees.get("commission_bps"), fees.get("min_commission"),
            fees.get("source", "default"),
        ),
        "| 印花税 | {} bps（仅卖出） | {} |".format(
            fees.get("stamp_duty_bps"), fees.get("source", "default"),
        ),
        "| 过户费 | {} bps | {} |".format(
            fees.get("transfer_fee_bps"), fees.get("source", "default"),
        ),
        "| 期货按手费 | {} 元/手 | {} |".format(
            fees.get("per_lot_fee"), fees.get("source", "default"),
        ),
        "| 最小交易单位 | {} 股 | {} |".format(
            lot.get("shares"), lot.get("source", "default"),
        ),
    ]
    if not t_plus.get("enforce_t1"):
        lines += [
            "",
            "> **注意**：T+1 未强制——A 股当日买入不可卖出，未建模会让当日回转收益偏高。",
        ]
    if fees.get("reported_fee") is not None:
        lines.append(f"- 报告费率字段：{fees['reported_fee']}")
    return lines


__all__ = [
    "PolicyConstants",
    "attach_trading_rules",
    "collect_trading_rules",
    "render_trading_rules",
    "rules_hash",
]
