"""Selection-stage tradability filter for A-share buy lists.

Even a perfect factor score is unusable if the name cannot actually be bought
at the next open. This module drops such names *before* they reach the
portfolio constructor:

  - ST / *ST risk-warning names (cannot be normal-position targets)
  - paused names (no tradable bar on the decision date)
  - limit-up names (buy orders cannot fill) and limit-down names (cannot exit)
  - names below a minimum turnover (illiquid, high impact cost)
  - freshly listed names below a minimum listing age (no stable history)

The module is pure: it takes already-resolved per-symbol snapshots and returns
the kept symbols plus a machine-readable rejection reason for each drop. No I/O,
no clock, no network.

Board limit width is derived from the security code so that STAR/ChiNext (±20%)
and Beijing Stock Exchange (±30%) names are not mis-judged as 10%-board names.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from quant.policies import limit_pct_for_symbol


class RejectionReason(StrEnum):
    """Why a symbol was removed from the tradable universe."""

    ST = "st"
    PAUSED = "paused"
    LIMIT_UP = "limit_up"
    LIMIT_DOWN = "limit_down"
    LOW_LIQUIDITY = "low_liquidity"
    NEW_LISTING = "new_listing"


@dataclass(frozen=True)
class TradabilityRules:
    """Thresholds for the tradability filter.

    ``min_amount`` / ``min_listing_days`` set to ``None`` disable that check.
    ``limit_tolerance`` is measured as a fraction of the previous close: a name
    counts as limit-up/down when it closes within ``limit_tolerance`` of the
    board's limit price (0.005 ≈ "within half a percentage point of the limit",
    i.e. the usual 9.5% heuristic on a 10% board).
    """

    exclude_st: bool = True
    exclude_paused: bool = True
    exclude_limit_up: bool = True
    exclude_limit_down: bool = True
    min_amount: float | None = 5e7
    min_listing_days: int | None = 60
    limit_tolerance: float = 0.005

    def __post_init__(self) -> None:
        if self.min_amount is not None and self.min_amount < 0:
            raise ValueError("min_amount must be >= 0 or None")
        if self.min_listing_days is not None and self.min_listing_days < 0:
            raise ValueError("min_listing_days must be >= 0 or None")
        if not 0.0 <= self.limit_tolerance < 1.0:
            raise ValueError("limit_tolerance must be in [0, 1)")


@dataclass(frozen=True)
class SymbolSnapshot:
    """Decision-date facts for a single symbol.

    ``None`` means "unknown": the corresponding check is skipped rather than
    guessed, so missing data never silently drops a name.
    """

    name: str = ""
    close: float | None = None
    prev_close: float | None = None
    amount: float | None = None
    listing_days: int | None = None
    paused: bool = False
    st: bool | None = None  # explicit flag; ``None`` -> infer from ``name``


@dataclass(frozen=True)
class TradabilityResult:
    """Outcome of a tradability screen."""

    kept: list[str]
    rejected: dict[str, RejectionReason]

    def summary(self) -> dict[str, int]:
        """Count rejections per reason (stable ordering, zero-filled)."""
        counts = {reason.value: 0 for reason in RejectionReason}
        for reason in self.rejected.values():
            counts[reason.value] += 1
        counts["kept"] = len(self.kept)
        return counts


def is_st_name(name: str) -> bool:
    """Return True for ST / \\*ST / delisting-period risk names."""
    if not name:
        return False
    upper = str(name).upper().replace(" ", "")
    return "ST" in upper or "退" in upper


def _is_at_limit(close: float, prev_close: float, pct: float, tolerance: float) -> int:
    """Return +1 (at upper limit), -1 (at lower limit) or 0 (inside the band)."""
    if prev_close <= 0:
        return 0
    band = tolerance * prev_close
    upper = prev_close * (1 + pct)
    lower = prev_close * (1 - pct)
    if abs(close - upper) <= band:
        return 1
    if abs(close - lower) <= band:
        return -1
    return 0


def classify_symbol(
    code: str,
    snapshot: SymbolSnapshot,
    rules: TradabilityRules,
) -> RejectionReason | None:
    """Return the first matching rejection reason, or ``None`` if tradable."""
    is_st = snapshot.st if snapshot.st is not None else is_st_name(snapshot.name)

    if rules.exclude_st and is_st:
        return RejectionReason.ST
    if rules.exclude_paused and snapshot.paused:
        return RejectionReason.PAUSED

    if (
        snapshot.close is not None
        and snapshot.prev_close is not None
        and snapshot.prev_close > 0
    ):
        pct = limit_pct_for_symbol(code, is_st=is_st)
        side = _is_at_limit(
            float(snapshot.close),
            float(snapshot.prev_close),
            pct,
            rules.limit_tolerance,
        )
        if side > 0 and rules.exclude_limit_up:
            return RejectionReason.LIMIT_UP
        if side < 0 and rules.exclude_limit_down:
            return RejectionReason.LIMIT_DOWN

    if (
        rules.min_amount is not None
        and snapshot.amount is not None
        and snapshot.amount < rules.min_amount
    ):
        return RejectionReason.LOW_LIQUIDITY

    if (
        rules.min_listing_days is not None
        and snapshot.listing_days is not None
        and snapshot.listing_days < rules.min_listing_days
    ):
        return RejectionReason.NEW_LISTING

    return None


def filter_tradable(
    symbols: Iterable[str],
    snapshots: Mapping[str, SymbolSnapshot],
    rules: TradabilityRules | None = None,
) -> TradabilityResult:
    """Split ``symbols`` into tradable and rejected, preserving input order.

    A symbol with no snapshot is treated as fully unknown and kept (missing data
    must not silently shrink the universe).
    """
    active = rules or TradabilityRules()
    kept: list[str] = []
    rejected: dict[str, RejectionReason] = {}
    for code in symbols:
        snapshot = snapshots.get(code)
        if snapshot is None:
            kept.append(code)
            continue
        reason = classify_symbol(code, snapshot, active)
        if reason is None:
            kept.append(code)
        else:
            rejected[code] = reason
    return TradabilityResult(kept=kept, rejected=rejected)


__all__ = [
    "RejectionReason",
    "SymbolSnapshot",
    "TradabilityResult",
    "TradabilityRules",
    "classify_symbol",
    "filter_tradable",
    "is_st_name",
    "limit_pct_for_symbol",
]
