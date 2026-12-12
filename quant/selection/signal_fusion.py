"""Multi-source signal fusion (plan 4.3 decision intelligence).

Combines multi-role research output (market / fundamentals / news / macro /
risk) with factor and ML scores into one auditable decision per symbol:

* every source contributes an explicit ``score``, ``weight`` and
  ``confidence`` (no hidden blending),
* conflicting sources are annotated instead of being averaged away,
* risk can veto a bullish consensus.

The module is duck-typed against ``quant.agent.roles.base.AnalystReport``
(``role`` / ``signals`` / ``risks`` / ``confidence`` / ``summary``), so callers
can also pass plain dicts or lightweight stand-ins.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_ROLE_WEIGHTS: dict[str, float] = {
    "market": 0.25,
    "fundamentals": 0.20,
    "news": 0.15,
    "macro": 0.10,
    "risk": 0.20,
}
DEFAULT_EXTERNAL_WEIGHTS: dict[str, float] = {
    "factor": 0.30,
    "ml": 0.25,
}

BULLISH_KEYWORDS = (
    "uptrend", "bullish", "strong", "undervalued", "growth", "positive",
    "beat", "inflow", "upgrade", "oversold", "near_low", "expansion",
    "support", "recovery",
)
BEARISH_KEYWORDS = (
    "downtrend", "bearish", "weak", "overvalued", "decline", "negative",
    "miss", "outflow", "downgrade", "overbought", "near_high", "contraction",
    "resistance", "deteriorating",
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


@dataclass(frozen=True)
class SignalSource:
    """One directional signal feeding the decision."""

    name: str
    score: float
    weight: float
    confidence: float = 1.0
    detail: str = ""
    veto: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _clamp(_as_float(self.score), -1.0, 1.0))
        object.__setattr__(self, "weight", max(_as_float(self.weight), 0.0))
        object.__setattr__(
            self, "confidence", _clamp(_as_float(self.confidence, 0.0), 0.0, 1.0)
        )

    @property
    def effective_weight(self) -> float:
        return self.weight * self.confidence


@dataclass(frozen=True)
class SignalContribution:
    """Per-source breakdown of the fused decision."""

    source: str
    score: float
    weight: float
    confidence: float
    contribution: float
    detail: str = ""
    veto: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "score": round(self.score, 6),
            "weight": round(self.weight, 6),
            "confidence": round(self.confidence, 6),
            "contribution": round(self.contribution, 6),
            "detail": self.detail,
            "veto": self.veto,
        }


@dataclass
class DecisionBundle:
    """Decision with provenance, weights and conflict annotations."""

    symbol: str
    score: float = 0.0
    confidence: float = 0.0
    action: str = "hold"
    contributions: list[SignalContribution] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dispersion: float = 0.0

    @property
    def sources(self) -> list[str]:
        return [c.source for c in self.contributions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "action": self.action,
            "score": round(self.score, 6),
            "confidence": round(self.confidence, 6),
            "dispersion": round(self.dispersion, 6),
            "sources": self.sources,
            "contributions": [c.to_dict() for c in self.contributions],
            "conflicts": list(self.conflicts),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# signal construction
# ---------------------------------------------------------------------------


def _keyword_score(texts: Iterable[str]) -> tuple[float, int, int]:
    joined = " ".join(str(t).lower() for t in texts)
    bull = sum(1 for kw in BULLISH_KEYWORDS if kw in joined)
    bear = sum(1 for kw in BEARISH_KEYWORDS if kw in joined)
    total = bull + bear
    if total == 0:
        return 0.0, 0, 0
    return (bull - bear) / total, bull, bear


def _field(report: Any, key: str, default: Any = None) -> Any:
    if isinstance(report, Mapping):
        return report.get(key, default)
    return getattr(report, key, default)


def signals_from_analyst_reports(
    reports: Iterable[Any],
    *,
    weights: Mapping[str, float] | None = None,
    default_weight: float = 0.10,
) -> list[SignalSource]:
    """Convert analyst reports into directional signals.

    A numeric ``data["score"]`` wins; otherwise the direction is inferred from
    a keyword lexicon so the rule-based analysts stay usable without an LLM.
    """
    role_weights = dict(DEFAULT_ROLE_WEIGHTS)
    role_weights.update(weights or {})

    sources: list[SignalSource] = []
    for report in reports:
        role = str(_field(report, "role", "unknown") or "unknown")
        data = _field(report, "data", {}) or {}
        raw_score = data.get("score") if isinstance(data, Mapping) else None
        bull = bear = 0
        if raw_score is None:
            raw_score, bull, bear = _keyword_score(
                list(_field(report, "signals", []) or [])
                + [str(_field(report, "summary", ""))]
            )

        score = _as_float(raw_score)
        risks = list(_field(report, "risks", []) or [])
        veto = role == "risk" and score <= -0.7
        if role == "risk" and score == 0.0 and risks:
            # A risk analyst that only flags risks is a mild negative.
            score = -0.3

        detail = str(_field(report, "summary", ""))[:160]
        if bull or bear:
            detail = f"{detail} (bull={bull}, bear={bear})"

        sources.append(
            SignalSource(
                name=role,
                score=score,
                weight=role_weights.get(role, default_weight),
                confidence=_as_float(_field(report, "confidence", 0.5), 0.0),
                detail=detail,
                veto=veto,
            )
        )
    return sources


def _normalize_cross_section(scores: Mapping[str, float]) -> dict[str, float]:
    numeric = {str(k): _as_float(v) for k, v in scores.items()}
    values = list(numeric.values())
    if not values:
        return {}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= 0:
        return dict.fromkeys(numeric, 0.0)
    return {key: math.tanh((value - mean) / std) for key, value in numeric.items()}


def signals_from_score_map(
    scores: Mapping[str, float],
    *,
    name: str,
    weight: float,
    symbol: str,
    confidence: float = 1.0,
) -> SignalSource:
    """Turn a raw factor/ML score map into one normalized signal for ``symbol``."""
    normalized = _normalize_cross_section(scores)
    return SignalSource(
        name=name,
        score=normalized.get(symbol, 0.0),
        weight=weight,
        confidence=confidence,
        detail=f"cross-sectional z-score among {len(scores)} symbols",
    )


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------


def _risk_veto_enabled(override: bool | None = None) -> bool:
    """Resolve the ``decision.risk_veto`` feature flag (default: enabled)."""
    if override is not None:
        return bool(override)
    try:
        from quant.config.feature_flags import flag

        return flag("decision.risk_veto")
    except Exception:  # config layer must never break decisions
        return True


def _conflict_notes(
    usable: Sequence[SignalSource],
    conflict_threshold: float,
    dispersion: float,
    dispersion_warning: float,
) -> list[str]:
    """Pairwise sign conflicts, falling back to a dispersion warning."""
    conflicts: list[str] = []
    for i, left in enumerate(usable):
        for right in usable[i + 1:]:
            if left.score * right.score >= 0:
                continue
            if min(abs(left.score), abs(right.score)) < conflict_threshold:
                continue
            conflicts.append(
                f"{left.name}({left.score:+.2f}) vs {right.name}({right.score:+.2f})"
            )
    if dispersion >= dispersion_warning and not conflicts:
        conflicts.append(f"signal disagreement: dispersion={dispersion:.2f}")
    return conflicts


def _resolve_action(
    score: float,
    vetoes: Sequence[SignalSource],
    veto_enabled: bool,
    buy_threshold: float,
) -> tuple[str, list[str]]:
    """Return the action plus any explanatory note for the veto/threshold path."""
    if vetoes and veto_enabled:
        note = "risk veto: " + ", ".join(f"{v.name}({v.score:+.2f})" for v in vetoes)
        return "avoid", [note]
    if vetoes:
        note = "risk veto disabled by feature flag (decision.risk_veto=false)"
        if score >= buy_threshold:
            return "buy", [note]
        if score <= -buy_threshold:
            return "avoid", [note]
        return "hold", [note]
    if score >= buy_threshold:
        return "buy", []
    if score <= -buy_threshold:
        return "avoid", []
    return "hold", []


def fuse_signals(
    symbol: str,
    sources: Sequence[SignalSource],
    *,
    buy_threshold: float = 0.20,
    conflict_threshold: float = 0.20,
    dispersion_warning: float = 0.60,
    risk_veto: bool | None = None,
) -> DecisionBundle:
    """Fuse directional signals into a decision with provenance and conflicts."""
    bundle = DecisionBundle(symbol=symbol)
    usable = [s for s in sources if s.effective_weight > 0]
    if not usable:
        bundle.notes.append("no_signal")
        return bundle

    total_weight = sum(s.effective_weight for s in usable)
    score = sum(s.score * s.effective_weight for s in usable) / total_weight
    mean_confidence = sum(s.confidence * s.weight for s in usable) / max(
        sum(s.weight for s in usable), 1e-12
    )
    dispersion = math.sqrt(
        sum(s.effective_weight * (s.score - score) ** 2 for s in usable) / total_weight
    )
    agreement = _clamp(1.0 - dispersion / 2.0, 0.0, 1.0)

    bundle.score = _clamp(score, -1.0, 1.0)
    bundle.dispersion = dispersion
    bundle.confidence = _clamp(mean_confidence * agreement, 0.0, 1.0)
    bundle.contributions = [
        SignalContribution(
            source=s.name,
            score=s.score,
            weight=s.weight,
            confidence=s.confidence,
            contribution=s.score * s.effective_weight / total_weight,
            detail=s.detail,
            veto=s.veto,
        )
        for s in sorted(usable, key=lambda s: -abs(s.score * s.effective_weight))
    ]

    bundle.conflicts = _conflict_notes(
        usable, conflict_threshold, dispersion, dispersion_warning
    )
    vetoes = [s for s in usable if s.veto]
    bundle.action, action_notes = _resolve_action(
        bundle.score, vetoes, _risk_veto_enabled(risk_veto), buy_threshold
    )
    bundle.notes.extend(action_notes)

    if bundle.conflicts:
        bundle.notes.append(f"{len(bundle.conflicts)} conflicting source pair(s)")
    return bundle


def fuse_decision(
    symbol: str,
    *,
    analyst_reports: Iterable[Any] = (),
    factor_scores: Mapping[str, float] | None = None,
    ml_scores: Mapping[str, float] | None = None,
    role_weights: Mapping[str, float] | None = None,
    external_weights: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> DecisionBundle:
    """Convenience entry point: analysts + factor + ML -> one decision."""
    weights = dict(DEFAULT_EXTERNAL_WEIGHTS)
    weights.update(external_weights or {})

    sources = signals_from_analyst_reports(analyst_reports, weights=role_weights)
    if factor_scores:
        sources.append(
            signals_from_score_map(
                factor_scores, name="factor", weight=weights["factor"], symbol=symbol
            )
        )
    if ml_scores:
        sources.append(
            signals_from_score_map(
                ml_scores, name="ml", weight=weights["ml"], symbol=symbol
            )
        )
    return fuse_signals(symbol, sources, **kwargs)


__all__ = [
    "SignalSource",
    "SignalContribution",
    "DecisionBundle",
    "DEFAULT_ROLE_WEIGHTS",
    "DEFAULT_EXTERNAL_WEIGHTS",
    "signals_from_analyst_reports",
    "signals_from_score_map",
    "fuse_signals",
    "fuse_decision",
]
