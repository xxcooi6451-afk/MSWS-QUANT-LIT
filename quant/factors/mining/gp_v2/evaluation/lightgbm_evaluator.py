"""Batch OOF incremental evaluation without training inside the GP loop."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class LightGBMMetrics:
    candidate_rank_ic: float
    candidate_rank_icir: float
    baseline_rank_ic: float
    conditional_rank_ic: float
    blended_rank_ic: float
    incremental_rank_ic: float
    n_dates: int
    n_rows: int
    coverage: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_index(series: pd.Series, name: str) -> None:
    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.MultiIndex):
        raise TypeError(f"{name} must be a Series with a (date, symbol) MultiIndex")
    if not {"date", "symbol"}.issubset(series.index.names):
        raise ValueError(f"{name} index levels must be named date and symbol")


def _daily_correlations(
    values: pd.Series,
    labels: pd.Series,
    min_names: int,
) -> pd.Series:
    frame = pd.DataFrame({"value": values, "label": labels})
    results = {}
    for date, group in frame.groupby(level="date", sort=True):
        if len(group) < min_names:
            continue
        value = group["value"].reset_index(drop=True)
        label = group["label"].reset_index(drop=True)
        if value.nunique() > 1 and label.nunique() > 1:
            results[pd.Timestamp(date)] = float(value.corr(label, method="spearman"))
    return pd.Series(results, dtype=float)


def _summary(daily: pd.Series) -> tuple[float, float, int]:
    daily = daily.dropna()
    if daily.empty:
        return 0.0, 0.0, 0
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    mean = float(daily.mean())
    return mean, mean / std if std > 0 else 0.0, int(len(daily))


class LightGBMEvaluator:
    """Measure a candidate's conditional value over fixed OOF challenger scores."""

    def __init__(
        self,
        baseline_predictions: pd.Series,
        forward_returns: pd.Series,
        *,
        development_end: str | pd.Timestamp,
        baseline_is_oof: bool,
        candidate_weight: float = 0.5,
        min_names: int = 3,
    ):
        if not baseline_is_oof:
            raise ValueError("baseline predictions must be explicitly OOF")
        if not 0 < candidate_weight <= 1:
            raise ValueError("candidate_weight must be in (0, 1]")
        _check_index(baseline_predictions, "baseline_predictions")
        _check_index(forward_returns, "forward_returns")
        self.baseline = baseline_predictions.astype(float)
        self.returns = forward_returns.astype(float)
        self.development_end = pd.Timestamp(development_end)
        self.candidate_weight = float(candidate_weight)
        self.min_names = int(min_names)
        self.trial_records_: list[dict[str, Any]] = []

    def _reject_holdout(self, series: pd.Series) -> None:
        dates = series.index.get_level_values("date")
        if len(dates) and dates.max() > self.development_end:
            raise ValueError("evaluation input contains rows after development_end")

    def evaluate(
        self,
        candidate: pd.Series,
        *,
        candidate_id: str = "",
    ) -> LightGBMMetrics:
        _check_index(candidate, "candidate")
        for series in (candidate, self.baseline, self.returns):
            self._reject_holdout(series)
        frame = pd.concat([
            candidate.rename("candidate"),
            self.baseline.rename("baseline"),
            self.returns.rename("returns"),
        ], axis=1, join="inner").dropna()
        if frame.empty:
            raise ValueError("candidate, OOF baseline and returns have no common rows")

        candidate_rank = frame["candidate"].groupby(level="date").rank(pct=True)
        baseline_rank = frame["baseline"].groupby(level="date").rank(pct=True)
        residual = pd.Series(index=frame.index, dtype=float)
        for _, group in frame.groupby(level="date"):
            base = baseline_rank.loc[group.index]
            cand = candidate_rank.loc[group.index]
            centered = base - base.mean()
            denominator = float(centered.dot(centered))
            beta = (
                float(centered.dot(cand - cand.mean()) / denominator)
                if denominator
                else 0.0
            )
            residual.loc[group.index] = cand - beta * base
        blended = (
            self.candidate_weight * candidate_rank
            + (1 - self.candidate_weight) * baseline_rank
        )

        candidate_daily = _daily_correlations(
            candidate_rank, frame["returns"], self.min_names
        )
        baseline_daily = _daily_correlations(
            baseline_rank, frame["returns"], self.min_names
        )
        conditional_daily = _daily_correlations(
            residual, frame["returns"], self.min_names
        )
        blended_daily = _daily_correlations(blended, frame["returns"], self.min_names)
        candidate_ic, candidate_icir, n_dates = _summary(candidate_daily)
        baseline_ic, _, _ = _summary(baseline_daily)
        conditional_ic, _, _ = _summary(conditional_daily)
        blended_ic, _, _ = _summary(blended_daily)
        metrics = LightGBMMetrics(
            candidate_rank_ic=candidate_ic,
            candidate_rank_icir=candidate_icir,
            baseline_rank_ic=baseline_ic,
            conditional_rank_ic=conditional_ic,
            blended_rank_ic=blended_ic,
            incremental_rank_ic=blended_ic - baseline_ic,
            n_dates=n_dates,
            n_rows=int(len(frame)),
            coverage=float(len(frame) / len(candidate)),
            status="ok" if n_dates else "insufficient_data",
        )
        self.trial_records_.append({
            "candidate_id": str(candidate_id),
            "trial_family": "lightgbm_oof_increment",
            "candidate_weight": self.candidate_weight,
            "metrics": metrics.to_dict(),
        })
        return metrics

    def evaluate_batch(
        self, candidates: Mapping[str, pd.Series]
    ) -> dict[str, LightGBMMetrics]:
        return {
            str(candidate_id): self.evaluate(values, candidate_id=str(candidate_id))
            for candidate_id, values in candidates.items()
        }


__all__ = ["LightGBMEvaluator", "LightGBMMetrics"]
