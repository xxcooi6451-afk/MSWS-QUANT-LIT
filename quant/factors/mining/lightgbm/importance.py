"""Feature attribution with explicit methods and cross-fold stability."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from quant.ml.attribution import explain_model


def booster_importance(booster: Any) -> pd.DataFrame:
    """Return native LightGBM Gain/Split importance without calling it SHAP."""
    if not hasattr(booster, "feature_name") and hasattr(booster, "model"):
        booster = booster.model
    gain = np.asarray(booster.feature_importance("gain"), dtype=float)
    split = np.asarray(booster.feature_importance("split"), dtype=float)
    names = list(booster.feature_name())
    if not (len(names) == len(gain) == len(split)):
        raise ValueError("LightGBM feature names and importance lengths differ")
    total = float(np.abs(gain).sum())
    report = pd.DataFrame({
        "feature": names,
        "gain": gain,
        "split": split,
        "gain_norm": np.abs(gain) / total if total > 0 else np.zeros(len(gain)),
    })
    return report.sort_values(
        "gain_norm", ascending=False, kind="stable"
    ).reset_index(drop=True)


def attribute_folds(
    folds: Iterable[tuple[int | str, Any, Any, Any]],
    *,
    method: str = "permutation",
    n_repeats: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Apply the shared ``quant.ml`` attribution implementation per fold."""
    rows: list[dict[str, Any]] = []
    for fold, model, features, labels in folds:
        attribution = explain_model(
            model,
            features,
            labels,
            method=method,
            n_repeats=n_repeats,
            random_state=random_state,
        )
        rows.extend(
            {
                "fold": fold,
                "feature": item.feature,
                "importance": item.importance,
                "importance_std": item.std,
                "method": attribution.method,
                "n_samples": attribution.n_samples,
            }
            for item in attribution.items
        )
    return pd.DataFrame(rows)


def summarize_importance(report: pd.DataFrame) -> pd.DataFrame:
    """Aggregate feature ranks and selection frequency across validation folds."""
    required = {"fold", "feature", "importance"}
    if not required.issubset(report.columns):
        raise ValueError(f"attribution report requires columns {sorted(required)}")
    if report.empty:
        return pd.DataFrame(columns=[
            "mean_importance", "std_importance", "selection_frequency",
            "mean_rank", "rank_std", "causal_claim",
        ])

    ranked = report.copy()
    ranked["rank"] = ranked.groupby("fold")["importance"].rank(
        ascending=False, method="average"
    )
    n_folds = int(ranked["fold"].nunique())
    summary = ranked.groupby("feature").agg(
        mean_importance=("importance", "mean"),
        std_importance=("importance", "std"),
        selection_frequency=("feature", "size"),
        mean_rank=("rank", "mean"),
        rank_std=("rank", "std"),
    )
    summary["selection_frequency"] = summary["selection_frequency"] / n_folds
    summary[["std_importance", "rank_std"]] = summary[
        ["std_importance", "rank_std"]
    ].fillna(0.0)
    summary["causal_claim"] = False
    return summary.sort_values("mean_importance", ascending=False, kind="stable")


__all__ = ["attribute_folds", "booster_importance", "summarize_importance"]
