"""Per-asset-class fee models for A-share / ETF / domestic futures (plan 6.2).

Scope is **A-share only** (domestic cash equities, ETFs and domestic index /
commodity futures). Hong Kong / US venues are deliberately out of scope.

TCA needs the *money* commission as an input, but the three asset classes are
charged very differently:

* **stock**（A股）: rate-based commission with a CNY minimum, transfer fee on
  both sides, and stamp duty on **sell only**;
* **ETF**: rate-based commission with a minimum, **no** stamp duty;
* **futures**: usually a flat fee **per contract (lot)**, not a bps rate.

``estimate_commission`` turns a :class:`FeeSchedule` plus a trade into a CNY
amount so ``analyze_execution(commission=...)`` stays consistent across assets.
Presets are configurable defaults, not investment advice — override them per
broker/account.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FeeSchedule:
    """One instrument's fee parameters (all rates in basis points)."""

    commission_bps: float = 0.0
    min_commission: float = 0.0
    stamp_duty_bps: float = 0.0
    transfer_fee_bps: float = 0.0
    per_lot_fee: float = 0.0
    lot_size: float = 1.0


# Documented defaults: A-share commission 2.5bps (min 5 CNY) + 5bps sell stamp
# duty + 0.1bps transfer fee; ETF drops stamp duty; futures 3 CNY/lot.
ASSET_FEE_PRESETS: Mapping[str, FeeSchedule] = {
    "stock": FeeSchedule(
        commission_bps=2.5,
        min_commission=5.0,
        stamp_duty_bps=5.0,
        transfer_fee_bps=0.1,
    ),
    "etf": FeeSchedule(commission_bps=2.5, min_commission=5.0),
    "futures": FeeSchedule(per_lot_fee=3.0),
}


def schedule_for(asset_type: str) -> FeeSchedule:
    """Return the preset schedule for ``asset_type`` (case-insensitive)."""
    key = str(asset_type).strip().lower()
    if key not in ASSET_FEE_PRESETS:
        raise ValueError(
            f"unknown asset_type {asset_type!r}; "
            f"available: {sorted(ASSET_FEE_PRESETS)}"
        )
    return ASSET_FEE_PRESETS[key]


def _is_sell(side: str) -> bool:
    return str(side).strip().lower() in {"sell", "s", "short"}


def estimate_commission(
    *,
    side: str,
    price: float,
    quantity: float,
    asset_type: str = "stock",
    schedule: FeeSchedule | None = None,
    multiplier: float = 1.0,
) -> float:
    """Return the CNY commission for one fill.

    Uses ``schedule`` when given, else the ``asset_type`` preset. ``multiplier``
    is the contract multiplier (1 for cash equities, >1 for index futures).
    """
    spec = schedule if schedule is not None else schedule_for(asset_type)
    qty = float(quantity)
    if qty <= 0:
        return 0.0
    notional = abs(float(price)) * qty * max(float(multiplier), 0.0)

    rate_bps = float(spec.transfer_fee_bps)
    if _is_sell(side):
        rate_bps += float(spec.stamp_duty_bps)
    fee = notional * rate_bps / 10_000.0

    if spec.commission_bps > 0:
        base = notional * float(spec.commission_bps) / 10_000.0
        fee += max(base, float(spec.min_commission))
    if spec.per_lot_fee > 0:
        lot_size = float(spec.lot_size) if spec.lot_size else 1.0
        fee += float(spec.per_lot_fee) * (qty / lot_size)
    return float(fee)


__all__ = [
    "FeeSchedule",
    "ASSET_FEE_PRESETS",
    "schedule_for",
    "estimate_commission",
]
