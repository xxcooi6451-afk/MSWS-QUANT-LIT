"""Same-budget out-of-fold benchmarks for cross-sectional factor models."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.common.reproducibility import frame_fingerprint
from quant.ml.models import create_model
from quant.ml.validation import purged_walk_forward_splits


@dataclass(frozen=True)
class BenchmarkConfig:
    """Fixed research budget and evaluation conventions."""

    n_splits: int = 5
    horizon_bars: int = 1
    purge_bars: int = 0
    models: tuple[str, ...] = ("equal", "ridge")
    model_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    top_quantile: float = 0.2
    min_names: int = 3
    one_way_cost_bps: float = 0.0
    random_state: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> BenchmarkConfig:
        import yaml

        config_path = Path(path) if path is not None else (
            Path(__file__).resolve().parents[3] / "config" / "lightgbm.yaml"
        )
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        research = dict(payload.get("research", {}))
        if "models" in research:
            research["models"] = tuple(research["models"])
        return cls(**research)


@dataclass
class BenchmarkResult:
    predictions: dict[str, pd.Series]
    metrics: dict[str, dict[str, float | int]]
    manifest: dict[str, Any]


def _validate_panel(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    if not isinstance(features.index, pd.MultiIndex):
        raise TypeError("features must use a (date, symbol) MultiIndex")
    if not {"date", "symbol"}.issubset(features.index.names):
        raise ValueError("features index levels must be named date and symbol")
    if features.index.has_duplicates:
        raise ValueError("features contain duplicate (date, symbol) rows")
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("features must be finite; infinite values are not missing")

    aligned = labels.reindex(features.index)
    frame = features.copy()
    frame["__label__"] = aligned
    n_before = len(frame)
    frame = frame.dropna()
    if frame.empty:
        raise ValueError("no usable rows after aligning features and labels")
    clean_labels = frame.pop("__label__").astype(float)
    clean_features = frame
    if not np.isfinite(clean_labels.to_numpy(dtype=float)).all():
        raise ValueError("labels must be finite after missing rows are removed")
    clean_features.attrs["n_dropped_rows"] = n_before - len(frame)
    return clean_features, clean_labels


def _validate_fold(
    train: np.ndarray,
    validation: np.ndarray,
    dates: pd.DatetimeIndex,
) -> None:
    if not len(train) or not len(validation):
        raise ValueError("each fold requires non-empty train and validation rows")
    train_dates = set(dates[train])
    validation_dates = set(dates[validation])
    if train_dates.intersection(validation_dates):
        raise ValueError("train and validation contain the same date")
    if max(train_dates) >= min(validation_dates):
        raise ValueError("training dates must precede validation dates")
    all_dates = pd.Series(dates)
    expected = all_dates.isin(validation_dates).sum()
    if expected != len(validation):
        raise ValueError("every date must be wholly inside one partition")


def _equal_weight_predictions(features: pd.DataFrame) -> pd.Series:
    ranked = features.groupby(level="date").rank(pct=True)
    return ranked.mean(axis=1).astype(float)


def _daily_metrics(
    predictions: pd.Series,
    labels: pd.Series,
    *,
    quantile: float,
    min_names: int,
    cost_bps: float,
) -> dict[str, float | int]:
    joined = pd.DataFrame({"prediction": predictions, "label": labels}).dropna()
    daily_ic: list[float] = []
    spreads: list[float] = []
    selected: list[tuple[pd.Timestamp, set[str]]] = []

    for date, group in joined.groupby(level="date", sort=True):
        if len(group) < min_names:
            continue
        pred = group["prediction"].reset_index(drop=True)
        label = group["label"].reset_index(drop=True)
        if pred.nunique() > 1 and label.nunique() > 1:
            daily_ic.append(float(pred.corr(label, method="spearman")))
        ordered = group.sort_values(["prediction", "symbol"], ascending=[False, True])
        k = max(1, int(len(ordered) * quantile))
        top = ordered.iloc[:k]
        bottom = ordered.iloc[-k:]
        spreads.append(float(top["label"].mean() - bottom["label"].mean()))
        selected.append((pd.Timestamp(date), set(top.index.get_level_values("symbol"))))

    turnovers = []
    for (_, previous), (_, current) in zip(selected, selected[1:], strict=False):
        union = previous | current
        turnovers.append(1.0 - len(previous & current) / len(union) if union else 0.0)
    ic_values: np.ndarray = np.asarray(daily_ic, dtype=float)
    ic_values = ic_values[np.isfinite(ic_values)]
    ic_mean = float(ic_values.mean()) if len(ic_values) else 0.0
    ic_std = float(ic_values.std(ddof=1)) if len(ic_values) > 1 else 0.0
    spread_mean = float(np.mean(spreads)) if spreads else 0.0
    turnover = float(np.mean(turnovers)) if turnovers else 0.0
    return {
        "rank_ic_mean": ic_mean,
        "rank_icir": ic_mean / ic_std if ic_std > 0 else 0.0,
        "rank_ic_std": ic_std,
        "quantile_spread_mean": spread_mean,
        "selection_turnover": turnover,
        "estimated_net_quantile_spread": spread_mean - turnover * cost_bps / 10_000,
        "n_dates": int(len(spreads)),
    }


def run_panel_benchmark(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    config: BenchmarkConfig | None = None,
    split_factory: Callable[
        ..., Iterable[tuple[np.ndarray, np.ndarray]]
    ] = purged_walk_forward_splits,
) -> BenchmarkResult:
    """Train each challenger on identical walk-forward folds and return OOF scores."""
    config = config or BenchmarkConfig()
    if not 0 < config.top_quantile <= 0.5:
        raise ValueError("top_quantile must be in (0, 0.5]")
    features, labels = _validate_panel(features, labels)
    dates = pd.DatetimeIndex(features.index.get_level_values("date"))
    folds = list(split_factory(
        dates,
        n_splits=config.n_splits,
        horizon_bars=config.horizon_bars,
        purge_bars=config.purge_bars,
    ))
    if not folds:
        raise ValueError("no validation folds were produced")

    prediction_parts: dict[str, list[pd.Series]] = {name: [] for name in config.models}
    fold_records = []
    seen_validation_dates: set[pd.Timestamp] = set()
    for fold_number, (train, validation) in enumerate(folds):
        train = np.asarray(train, dtype=int)
        validation = np.asarray(validation, dtype=int)
        _validate_fold(train, validation, dates)
        validation_dates = set(dates[validation])
        if seen_validation_dates.intersection(validation_dates):
            raise ValueError("validation dates overlap across folds")
        seen_validation_dates.update(validation_dates)
        fold_records.append({
            "fold": fold_number,
            "train_start": str(dates[train].min().date()),
            "train_end": str(dates[train].max().date()),
            "validation_start": str(dates[validation].min().date()),
            "validation_end": str(dates[validation].max().date()),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
        })

        for name in config.models:
            if name == "equal":
                values = _equal_weight_predictions(features.iloc[validation]).to_numpy()
            else:
                params = dict(config.model_params.get(name, {}))
                if name == "lightgbm":
                    params.setdefault("random_state", config.random_state)
                model = create_model(name, **params)
                model.fit(
                    features.iloc[train].to_numpy(dtype=float),
                    labels.iloc[train].to_numpy(dtype=float),
                )
                values = model.predict(features.iloc[validation].to_numpy(dtype=float))
            prediction_parts[name].append(pd.Series(
                np.asarray(values, dtype=float),
                index=features.index[validation],
                name=name,
            ))

    predictions = {
        name: pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
        for name, parts in prediction_parts.items()
    }
    metrics = {
        name: _daily_metrics(
            values,
            labels,
            quantile=config.top_quantile,
            min_names=config.min_names,
            cost_bps=config.one_way_cost_bps,
        )
        for name, values in predictions.items()
    }
    feature_hash = frame_fingerprint(features)
    label_hash = frame_fingerprint(labels.to_frame("forward_return"))
    manifest = {
        **asdict(config),
        "feature_names": list(features.columns),
        "n_rows": int(len(features)),
        "n_dates": int(dates.nunique()),
        "n_dropped_rows": int(features.attrs.get("n_dropped_rows", 0)),
        "data_fingerprint": hashlib.sha256(
            (feature_hash + label_hash).encode("ascii")
        ).hexdigest(),
        "folds": fold_records,
    }
    return BenchmarkResult(predictions, metrics, manifest)


def run_nested_optuna_benchmark(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    config: BenchmarkConfig | None = None,
    inner_splits: int = 3,
    n_trials: int = 20,
    timeout: float | None = None,
    n_estimators: int = 300,
) -> BenchmarkResult:
    """Nested date-purged Optuna evaluation for the LightGBM challenger.

    The caller must remove any final holdout before calling this function. Each
    Optuna study receives only its outer training rows; outer validation rows
    are used exclusively for the final prediction of that fold.
    """
    config = config or BenchmarkConfig(models=("lightgbm",))
    features, labels = _validate_panel(features, labels)
    dates = pd.DatetimeIndex(features.index.get_level_values("date"))
    outer_folds = list(purged_walk_forward_splits(
        dates,
        n_splits=config.n_splits,
        horizon_bars=config.horizon_bars,
        purge_bars=config.purge_bars,
    ))
    prediction_parts = []
    fold_records = []
    trial_records: list[dict[str, Any]] = []

    for fold_number, (train, validation) in enumerate(outer_folds):
        train = np.asarray(train, dtype=int)
        validation = np.asarray(validation, dtype=int)
        _validate_fold(train, validation, dates)
        inner_dates = dates[train]
        inner_folds = list(purged_walk_forward_splits(
            inner_dates,
            n_splits=inner_splits,
            horizon_bars=config.horizon_bars,
            purge_bars=config.purge_bars,
        ))
        for inner_train, inner_validation in inner_folds:
            _validate_fold(inner_train, inner_validation, inner_dates)

        def objective(trial: Any, *, train: np.ndarray = train, inner_folds: list[tuple[np.ndarray, np.ndarray]] = inner_folds) -> float:
            from quant.ml.lgbm_ashare import suggest_ashare_params

            suggested = suggest_ashare_params(trial)
            scores = []
            for inner_train, inner_validation in inner_folds:
                outer_train_rows = train[inner_train]
                outer_validation_rows = train[inner_validation]
                params = dict(config.model_params.get("lightgbm", {}))
                params.update(suggested)
                params.update({
                    "n_estimators": n_estimators,
                    "random_state": config.random_state,
                })
                model = create_model("lightgbm", **params)
                model.fit(
                    features.iloc[outer_train_rows].to_numpy(dtype=float),
                    labels.iloc[outer_train_rows].to_numpy(dtype=float),
                )
                inner_predictions = pd.Series(
                    np.asarray(model.predict(
                        features.iloc[outer_validation_rows].to_numpy(dtype=float)
                    ), dtype=float),
                    index=features.index[outer_validation_rows],
                )
                score = _daily_metrics(
                    inner_predictions,
                    labels,
                    quantile=config.top_quantile,
                    min_names=config.min_names,
                    cost_bps=config.one_way_cost_bps,
                )["rank_ic_mean"]
                scores.append(float(score))
            return float(np.mean(scores)) if scores else 0.0

        best_params: dict[str, Any] = {}
        try:
            import optuna
        except ImportError:
            optuna = None
        if optuna is not None and n_trials > 0:
            sampler = optuna.samplers.TPESampler(seed=config.random_state + fold_number)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(objective, n_trials=n_trials, timeout=timeout)
            best_params = dict(study.best_params)
            trial_records.extend(
                {
                    "outer_fold": fold_number,
                    "number": trial.number,
                    "state": str(trial.state),
                    "value": trial.value,
                    "params": dict(trial.params),
                }
                for trial in study.trials
            )

        params = dict(config.model_params.get("lightgbm", {}))
        params.update(best_params)
        params.update({
            "n_estimators": n_estimators,
            "random_state": config.random_state,
        })
        model = create_model("lightgbm", **params)
        model.fit(
            features.iloc[train].to_numpy(dtype=float),
            labels.iloc[train].to_numpy(dtype=float),
        )
        values = np.asarray(
            model.predict(features.iloc[validation].to_numpy(dtype=float)),
            dtype=float,
        )
        prediction_parts.append(pd.Series(
            values, index=features.index[validation], name="lightgbm",
        ))
        fold_records.append({
            "fold": fold_number,
            "train_start": str(dates[train].min().date()),
            "train_end": str(dates[train].max().date()),
            "validation_start": str(dates[validation].min().date()),
            "validation_end": str(dates[validation].max().date()),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "best_params": best_params,
        })

    predictions = {"lightgbm": pd.concat(prediction_parts).sort_index()}
    metrics = {
        "lightgbm": _daily_metrics(
            predictions["lightgbm"],
            labels,
            quantile=config.top_quantile,
            min_names=config.min_names,
            cost_bps=config.one_way_cost_bps,
        )
    }
    feature_hash = frame_fingerprint(features)
    label_hash = frame_fingerprint(labels.to_frame("forward_return"))
    manifest = {
        **asdict(config),
        "models": ("lightgbm",),
        "nested_optuna": True,
        "inner_splits": int(inner_splits),
        "requested_trials_per_fold": int(n_trials),
        "n_estimators": int(n_estimators),
        "feature_names": list(features.columns),
        "n_rows": int(len(features)),
        "n_dropped_rows": int(features.attrs.get("n_dropped_rows", 0)),
        "data_fingerprint": hashlib.sha256(
            (feature_hash + label_hash).encode("ascii")
        ).hexdigest(),
        "folds": fold_records,
        "trial_records": trial_records,
    }
    return BenchmarkResult(predictions, metrics, manifest)


def prediction_frame(result: BenchmarkResult, model: str) -> pd.DataFrame:
    """Export OOF scores using the trading adapters' column contract."""
    if model not in result.predictions:
        raise KeyError(f"unknown benchmark model: {model}")
    predictions = result.predictions[model]
    index = predictions.index
    return pd.DataFrame({
        "trade_date": index.get_level_values("date").strftime("%Y-%m-%d"),
        "ts_code": index.get_level_values("symbol").astype(str),
        "score": predictions.to_numpy(dtype=float),
    })


__all__ = [
    "BenchmarkConfig",
    "BenchmarkResult",
    "prediction_frame",
    "run_nested_optuna_benchmark",
    "run_panel_benchmark",
]
