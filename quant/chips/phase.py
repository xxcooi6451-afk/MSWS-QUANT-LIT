"""Rule-based chip phase classifier (accumulate / wash / markup / distribute).

Outputs a label + confidence. This is *not* a trading signal and does not
claim to identify true institutional holdings.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from quant.chips.metrics import derive_metrics, low_lock_ratio
from quant.chips.peaks import detect_peaks, morphology, peak_migration

if TYPE_CHECKING:
    from quant.chips.engine import CyqSnapshot


@dataclass(frozen=True)
class PhaseResult:
    phase: str  # accumulate | wash | markup | distribute | unknown
    confidence: float
    scores: dict[str, float]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_phase(
    series: Sequence[CyqSnapshot],
    *,
    min_margin: float = 0.08,
) -> PhaseResult:
    """Score four classic phases; pick the winner if margin is clear."""
    if len(series) < 3:
        return PhaseResult(
            phase="unknown",
            confidence=0.0,
            scores={},
            reasons=["need >=3 snapshots"],
        )

    cur = series[-1]
    prev = series[-2]
    cur_m = derive_metrics(cur)
    prev_m = derive_metrics(prev)
    peaks = detect_peaks(cur)
    morph = morphology(peaks, cur)
    mig = peak_migration(series, lookback=min(8, len(series)))
    lock = low_lock_ratio(cur)
    lock_prev = low_lock_ratio(prev)

    profit = cur_m.get("profit_ratio")
    conc90 = cur_m.get("concentration90")
    turnover = cur.turnover
    vol_ratio = (
        cur.volume / prev.volume if prev.volume and prev.volume > 0 else 1.0
    )
    slope = mig.get("slope_pct")
    shape = morph.get("shape")
    primary_vs_close = morph.get("primary_vs_close")

    scores = {
        "accumulate": 0.0,
        "wash": 0.0,
        "markup": 0.0,
        "distribute": 0.0,
    }
    reasons: dict[str, list[str]] = {k: [] for k in scores}

    # --- accumulate: low single dense peak, tightening concentration ---
    if shape in ("single_dense", "single_loose"):
        scores["accumulate"] += 0.25
        reasons["accumulate"].append(f"shape={shape}")
    if (
        conc90 is not None
        and prev_m.get("concentration90") is not None
        and conc90 < prev_m["concentration90"]
    ):
        scores["accumulate"] += 0.2
        reasons["accumulate"].append("conc90 tightening")
    if primary_vs_close is not None and -0.08 <= primary_vs_close <= 0.05:
        scores["accumulate"] += 0.15
        reasons["accumulate"].append("peak near/below close")
    if 0.005 <= turnover <= 0.05:
        scores["accumulate"] += 0.15
        reasons["accumulate"].append("mild turnover")
    if lock >= lock_prev:
        scores["accumulate"] += 0.15
        reasons["accumulate"].append("low-lock rising")
    if profit is not None and profit < 0.55:
        scores["accumulate"] += 0.1
        reasons["accumulate"].append("profit not extreme")

    # --- wash: peak not climbing, profit drops, price revisits cost zone ---
    if slope is not None and abs(slope) < 0.03:
        scores["wash"] += 0.25
        reasons["wash"].append("peak flat")
    if (
        profit is not None
        and prev_m.get("profit_ratio") is not None
        and profit < prev_m["profit_ratio"] - 0.05
    ):
        scores["wash"] += 0.25
        reasons["wash"].append("profit pullback")
    avg = cur_m.get("avg_cost")
    if avg and cur.close:
        if abs(cur.close / avg - 1.0) < 0.04:
            scores["wash"] += 0.2
            reasons["wash"].append("price at avg cost")
        c90_hi = cur_m.get("cost90_high")
        if c90_hi and abs(cur.close / c90_hi - 1.0) < 0.03:
            scores["wash"] += 0.15
            reasons["wash"].append("retest cost90 high")
    if turnover < 0.08:
        scores["wash"] += 0.1
        reasons["wash"].append("not euphoric volume")

    # --- markup: peak climbing, cost divergence, high profit held ---
    if slope is not None and slope > 0.02:
        scores["markup"] += 0.3
        reasons["markup"].append("peak climbing")
    if profit is not None and profit >= 0.6:
        scores["markup"] += 0.2
        reasons["markup"].append("elevated profit")
    # short vs infinite cost proxy: recent peak vs long avg cost
    drift = mig.get("vs_avg_cost_drift")
    if drift is not None and drift > 0.03:
        scores["markup"] += 0.2
        reasons["markup"].append("peak above avg cost")
    if shape in ("single_dense", "single_loose") and slope and slope > 0:
        scores["markup"] += 0.15
        reasons["markup"].append("single peak advancing")
    if vol_ratio >= 1.1:
        scores["markup"] += 0.1
        reasons["markup"].append("volume expanding")

    # --- distribute: high double peak / low peak decaying / profit retreat ---
    if shape in ("double", "multi"):
        scores["distribute"] += 0.3
        reasons["distribute"].append(f"shape={shape}")
    if profit is not None and profit >= 0.85:
        scores["distribute"] += 0.15
        reasons["distribute"].append("profit very high")
    if (
        profit is not None
        and prev_m.get("profit_ratio") is not None
        and prev_m["profit_ratio"] >= 0.8
        and profit < prev_m["profit_ratio"] - 0.08
    ):
        scores["distribute"] += 0.25
        reasons["distribute"].append("profit rolling over from high")
    if lock < lock_prev - 0.02:
        scores["distribute"] += 0.15
        reasons["distribute"].append("low chips unlocked")
    if vol_ratio >= 1.3 and profit is not None and profit >= 0.7:
        scores["distribute"] += 0.15
        reasons["distribute"].append("high profit + volume spike")

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best, best_s = ranked[0]
    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_s - second_s
    if best_s < 0.35 or margin < min_margin:
        return PhaseResult(
            phase="unknown",
            confidence=float(max(0.0, best_s)),
            scores=scores,
            reasons=[f"ambiguous best={best} score={best_s:.2f} margin={margin:.2f}"],
        )
    conf = min(1.0, best_s / 1.2 * (0.5 + margin))
    return PhaseResult(
        phase=best,
        confidence=float(conf),
        scores=scores,
        reasons=reasons[best],
    )


__all__ = ["PhaseResult", "classify_phase"]
