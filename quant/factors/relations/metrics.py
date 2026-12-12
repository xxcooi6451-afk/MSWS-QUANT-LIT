"""Aligned statistical measurements used by the factor relation graph."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

type Vector = pd.Series | np.ndarray | Iterable[float]


class MetricComputationError(ValueError):
    """A metric cannot be estimated without inventing data or precision."""


@dataclass(frozen=True)
class MetricResult:
    method: str
    effect_size: float
    sample_count: int
    p_value: float
    stability: tuple[float, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.method:
            raise ValueError("metric method is required")
        if not math.isfinite(self.effect_size):
            raise ValueError("metric effect_size must be finite")
        if self.sample_count < 1:
            raise ValueError("metric sample_count must be positive")
        if not 0.0 <= self.p_value <= 1.0:
            raise ValueError("metric p_value must be a probability")
        object.__setattr__(self, "metadata", dict(self.metadata))


def _aligned_frame(values: Mapping[str, Vector]) -> pd.DataFrame:
    series = {}
    for name, value in values.items():
        if isinstance(value, pd.Series):
            if not value.index.is_unique:
                raise MetricComputationError(f"{name} index must be unique")
            series[name] = pd.to_numeric(value, errors="coerce")
        else:
            raw_values = list(value) if not isinstance(value, np.ndarray) else value
            array: np.ndarray = np.asarray(raw_values)
            if array.ndim != 1:
                raise MetricComputationError(f"{name} must be one-dimensional")
            series[name] = pd.Series(array)
    frame = pd.concat(series.values(), axis=1, join="inner")
    frame.columns = list(values)
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def _correlation_result(
    frame: pd.DataFrame,
    *,
    method: str,
    degrees_used: int = 0,
    metadata: dict[str, Any] | None = None,
) -> MetricResult:
    sample_count = len(frame)
    if sample_count < 2:
        raise MetricComputationError("correlation requires at least 2 paired samples")
    left = frame.iloc[:, 0].to_numpy(dtype=float)
    right = frame.iloc[:, 1].to_numpy(dtype=float)
    if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        raise MetricComputationError("correlation requires variation in both inputs")
    effect = float(np.corrcoef(left, right)[0, 1])
    degrees_freedom = sample_count - 2 - degrees_used
    if sample_count == 2 or degrees_freedom <= 0:
        p_value = 1.0
    elif abs(effect) >= 1.0:
        p_value = 0.0
    else:
        t_stat = abs(effect) * math.sqrt(
            degrees_freedom / max(1e-30, 1.0 - effect**2)
        )
        p_value = float(2 * stats.t.sf(t_stat, degrees_freedom))
    return MetricResult(
        method=method,
        effect_size=effect,
        sample_count=sample_count,
        p_value=p_value,
        metadata=metadata or {},
    )


def pearson_correlation(left: Vector, right: Vector) -> MetricResult:
    frame = _aligned_frame({"left": left, "right": right})
    return _correlation_result(frame, method="pearson")


def pairwise_correlation(
    left: Vector,
    right: Vector,
    *,
    method: str = "pearson",
    min_samples: int = 12,
    stability_blocks: int = 4,
) -> MetricResult:
    if method not in {"pearson", "spearman"}:
        raise ValueError("pairwise correlation method must be pearson or spearman")
    frame = _aligned_frame({"left": left, "right": right})
    if len(frame) < min_samples:
        raise MetricComputationError(
            f"correlation requires at least {min_samples} paired samples"
        )
    if method == "spearman":
        frame = frame.rank(axis=0, method="average")
    result = _correlation_result(frame, method=method)
    stability: list[float] = []
    for segment in np.array_split(
        np.arange(len(frame)), min(stability_blocks, len(frame))
    ):
        if len(segment) < 2:
            continue
        block = frame.iloc[segment]
        if (
            block.iloc[:, 0].nunique() < 2
            or block.iloc[:, 1].nunique() < 2
        ):
            continue
        stability.append(float(
            block.iloc[:, 0].corr(block.iloc[:, 1], method="pearson")
        ))
    return replace(result, stability=tuple(stability))


def _residual(values: np.ndarray, controls: np.ndarray) -> tuple[np.ndarray, int]:
    design = np.column_stack([np.ones(len(values)), controls])
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    rank = int(np.linalg.matrix_rank(design))
    return values - design @ coefficients, max(0, rank - 1)


def partial_correlation(
    left: Vector,
    right: Vector,
    controls: Iterable[Vector],
) -> MetricResult:
    control_values = list(controls)
    if not control_values:
        raise MetricComputationError("partial correlation requires a control")
    values: dict[str, Vector] = {"left": left, "right": right}
    values.update({
        f"control_{index}": control
        for index, control in enumerate(control_values)
    })
    frame = _aligned_frame(values)
    if len(frame) < len(control_values) + 3:
        raise MetricComputationError("partial correlation has too few paired samples")
    controls_array = frame.iloc[:, 2:].to_numpy(dtype=float)
    left_residual, left_df = _residual(
        frame.iloc[:, 0].to_numpy(dtype=float), controls_array
    )
    right_residual, right_df = _residual(
        frame.iloc[:, 1].to_numpy(dtype=float), controls_array
    )
    residual_frame = pd.DataFrame({
        "left": left_residual,
        "right": right_residual,
    })
    return _correlation_result(
        residual_frame,
        method="partial_pearson",
        degrees_used=max(left_df, right_df),
        metadata={"control_count": len(control_values)},
    )


def _quantile_codes(values: pd.Series, bins: int) -> np.ndarray:
    if values.nunique() <= 1:
        return np.zeros(len(values), dtype=int)
    ranks = values.rank(method="average").to_numpy(dtype=float)
    codes: np.ndarray = np.floor(
        (ranks - 1.0) * bins / len(values)
    ).astype(int)
    codes[codes < 0] = 0
    codes[codes >= bins] = bins - 1
    return codes


def _mi_effect(frame: pd.DataFrame, n_bins: int) -> float:
    left_codes = _quantile_codes(frame.iloc[:, 0], n_bins)
    right_codes = _quantile_codes(frame.iloc[:, 1], n_bins)
    table: np.ndarray = np.zeros((n_bins, n_bins), dtype=float)
    np.add.at(table, (left_codes, right_codes), 1.0)
    probability = table / len(frame)
    expected = (
        probability.sum(axis=1, keepdims=True)
        @ probability.sum(axis=0, keepdims=True)
    )
    nonzero = probability > 0
    effect = float(np.sum(
        probability[nonzero]
        * np.log(probability[nonzero] / expected[nonzero])
    ))
    return max(0.0, effect)


def _vector_mi_stability(
    frame: pd.DataFrame,
    *,
    n_bins: int,
    stability_blocks: int,
) -> tuple[float, ...]:
    values = []
    for segment in np.array_split(
        np.arange(len(frame)), min(stability_blocks, len(frame))
    ):
        block = frame.iloc[segment]
        if (
            len(block) < n_bins * 2
            or block.iloc[:, 0].nunique() < 2
            or block.iloc[:, 1].nunique() < 2
        ):
            continue
        values.append(_mi_effect(block, n_bins))
    return tuple(values)


def mutual_information(
    left: Vector,
    right: Vector,
    *,
    n_bins: int = 10,
    min_samples: int = 12,
    stability_blocks: int = 4,
) -> MetricResult:
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("mutual-information bins must be an integer >= 2")
    frame = _aligned_frame({"left": left, "right": right})
    required = max(min_samples, n_bins * 2)
    if len(frame) < required:
        raise MetricComputationError(
            f"mutual information requires at least {required} paired samples"
        )
    if frame["left"].nunique() < 2 or frame["right"].nunique() < 2:
        raise MetricComputationError("mutual information requires non-constant inputs")
    left_codes = _quantile_codes(frame["left"], n_bins)
    right_codes = _quantile_codes(frame["right"], n_bins)
    table: np.ndarray = np.zeros((n_bins, n_bins), dtype=float)
    np.add.at(table, (left_codes, right_codes), 1.0)
    occupied = table[table.sum(axis=1) > 0]
    occupied = occupied[:, occupied.sum(axis=0) > 0]
    if min(occupied.shape) >= 2:
        chi2 = stats.chi2_contingency(occupied, correction=False)
        p_value = float(chi2.pvalue)
    else:
        raise MetricComputationError(
            "mutual information requires at least two occupied bins per input"
        )
    effect = _mi_effect(frame, n_bins)
    return MetricResult(
        method="mutual_information",
        effect_size=effect,
        sample_count=len(frame),
        p_value=p_value,
        stability=_vector_mi_stability(
            frame, n_bins=n_bins, stability_blocks=stability_blocks
        ),
        metadata={"bins": n_bins, "unit": "nats"},
    )


def _aligned_panels(
    panels: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    if not panels or any(
        not isinstance(panel, pd.DataFrame) for panel in panels.values()
    ):
        raise MetricComputationError("panel metrics require DataFrames")
    iterator = iter(panels.values())
    common_index = next(iterator).index
    common_columns = panels[next(iter(panels))].columns
    for panel in panels.values():
        common_index = common_index.intersection(panel.index)
        common_columns = common_columns.intersection(panel.columns)
    common_index = common_index.sort_values()
    if common_index.empty or common_columns.empty:
        raise MetricComputationError("panels have no aligned dates and assets")
    return {
        name: panel.loc[common_index, common_columns]
        for name, panel in panels.items()
    }


def _mean_test(values: list[float]) -> tuple[float, float]:
    if not values:
        raise MetricComputationError("metric has no valid periods")
    effect = float(np.mean(values))
    if len(values) < 2:
        return effect, 1.0
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation <= 1e-12:
        return effect, 0.0 if abs(effect) > 1e-12 else 1.0
    t_stat = effect / (standard_deviation / math.sqrt(len(values)))
    return effect, float(2 * stats.t.sf(abs(t_stat), len(values) - 1))


def _stability(values: list[float], parts: int = 4) -> tuple[float, ...]:
    count = min(parts, len(values))
    return tuple(
        float(np.mean(segment))
        for segment in np.array_split(np.asarray(values), count)
        if len(segment)
    )


def conditional_ic(
    candidate: pd.DataFrame,
    forward_returns: pd.DataFrame,
    controls: Iterable[pd.DataFrame],
    *,
    min_assets: int = 4,
    min_periods: int = 4,
    stability_blocks: int = 4,
) -> MetricResult:
    """Measure daily rank IC after residualizing both sides on control ranks."""
    control_panels = list(controls)
    if not control_panels:
        raise MetricComputationError("conditional IC requires at least one control")
    panels: dict[str, pd.DataFrame] = {
        "candidate": candidate,
        "forward": forward_returns,
    }
    panels.update({
        f"control_{index}": control
        for index, control in enumerate(control_panels)
    })
    aligned = _aligned_panels(panels)
    if len(aligned["candidate"].index) < min_periods:
        raise MetricComputationError(
            f"conditional IC requires at least {min_periods} periods"
        )
    daily: list[float] = []
    for date in aligned["candidate"].index:
        values: dict[str, Vector] = {
            "candidate": aligned["candidate"].loc[date],
            "forward": aligned["forward"].loc[date],
        }
        values.update({
            f"control_{index}": aligned[f"control_{index}"].loc[date]
            for index in range(len(control_panels))
        })
        frame = _aligned_frame(values)
        if len(frame) < max(min_assets, len(control_panels) + 3):
            continue
        ranked = frame.rank(axis=0, method="average").to_numpy(dtype=float)
        control_values = ranked[:, 2:]
        candidate_residual, _ = _residual(ranked[:, 0], control_values)
        forward_residual, _ = _residual(ranked[:, 1], control_values)
        if (
            np.std(candidate_residual) <= 1e-12
            or np.std(forward_residual) <= 1e-12
        ):
            continue
        daily.append(float(np.corrcoef(candidate_residual, forward_residual)[0, 1]))
    if len(daily) < min_periods:
        raise MetricComputationError(
            f"conditional IC requires at least {min_periods} valid periods"
        )
    effect, p_value = _mean_test(daily)
    return MetricResult(
        method="conditional_rank_ic",
        effect_size=effect,
        sample_count=len(daily),
        p_value=p_value,
        stability=_stability(daily, stability_blocks),
        metadata={"control_count": len(control_panels)},
    )


def conditional_rank_ic(
    source: pd.DataFrame,
    target: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    min_assets: int = 4,
    min_periods: int = 4,
    stability_blocks: int = 4,
) -> MetricResult:
    """Evaluate target conditional on source, matching the directed edge."""
    result = conditional_ic(
        target,
        forward_returns,
        [source],
        min_assets=min_assets,
        min_periods=min_periods,
        stability_blocks=stability_blocks,
    )
    return replace(result, metadata={
        **result.metadata,
        "definition": "partial_cross_sectional_rank_ic",
    })


def incremental_rank_ic(
    source: pd.DataFrame,
    target: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    min_assets: int = 4,
    min_periods: int = 4,
    stability_blocks: int = 4,
) -> MetricResult:
    """Measure target's increment when added to an equal-weight source blend."""
    aligned = _aligned_panels({
        "source": source,
        "target": target,
        "forward": forward_returns,
    })
    if len(aligned["source"].index) < min_periods:
        raise MetricComputationError(
            f"incremental IC requires at least {min_periods} periods"
        )
    deltas: list[float] = []
    baseline_values: list[float] = []
    combined_values: list[float] = []
    for date in aligned["source"].index:
        frame = _aligned_frame({
            "source": aligned["source"].loc[date],
            "target": aligned["target"].loc[date],
            "forward": aligned["forward"].loc[date],
        })
        if len(frame) < min_assets:
            continue
        ranked = frame.rank(axis=0, method="average")
        combined = (ranked["source"] + ranked["target"]) / 2.0
        if (
            ranked["source"].nunique() < 2
            or ranked["forward"].nunique() < 2
            or combined.nunique() < 2
        ):
            continue
        baseline = float(ranked["source"].corr(ranked["forward"]))
        combined_ic = float(combined.corr(ranked["forward"]))
        baseline_values.append(baseline)
        combined_values.append(combined_ic)
        deltas.append(combined_ic - baseline)
    if len(deltas) < min_periods:
        raise MetricComputationError(
            "incremental IC has no valid cross-sections for min_periods"
        )
    effect, p_value = _mean_test(deltas)
    return MetricResult(
        method="incremental_rank_ic",
        effect_size=effect,
        sample_count=len(deltas),
        p_value=p_value,
        stability=_stability(deltas, stability_blocks),
        metadata={
            "definition": "combined_rank_ic_increment",
            "baseline_ic": float(np.mean(baseline_values)),
            "combined_ic": float(np.mean(combined_values)),
            "source_weight": 0.5,
            "target_weight": 0.5,
        },
    )


__all__ = [
    "MetricComputationError",
    "MetricResult",
    "conditional_ic",
    "conditional_rank_ic",
    "incremental_rank_ic",
    "mutual_information",
    "pairwise_correlation",
    "partial_correlation",
    "pearson_correlation",
]
