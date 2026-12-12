"""Model attribution for ML factor synthesis (plan 4.2).

Reports which factors drive a fitted model's predictions. Method resolution is
deliberately offline-friendly:

1. ``shap`` when the package is installed and the estimator is supported;
2. permutation importance (scikit-learn) otherwise;
3. intrinsic ``feature_importances_`` / ``coef_`` as the last resort.

Every path produces the same :class:`ModelAttribution` shape so reports and the
dashboard do not need to branch on the method.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeatureAttribution:
    """Importance of one feature for a fitted model."""

    feature: str
    importance: float
    std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "importance": float(self.importance),
            "std": float(self.std),
        }


@dataclass
class ModelAttribution:
    """Attribution report for one fitted model."""

    method: str
    items: list[FeatureAttribution] = field(default_factory=list)
    n_samples: int = 0
    n_features: int = 0
    score: float | None = None
    notes: str | None = None

    def top(self, k: int = 10) -> list[FeatureAttribution]:
        return self.items[:k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "score": self.score,
            "notes": self.notes,
            "items": [item.to_dict() for item in self.items],
        }

    def to_markdown(self, title: str = "模型因子贡献归因") -> str:
        lines = [
            f"### {title}",
            "",
            f"- 方法：`{self.method}`",
            f"- 样本数：{self.n_samples}",
            f"- 特征数：{self.n_features}",
        ]
        if self.score is not None:
            lines.append(f"- 基线得分：{self.score:.4f}")
        if self.notes:
            lines.append(f"- 说明：{self.notes}")
        lines += ["", "| 排名 | 因子 | 重要性 | 标准差 |", "| --- | --- | --- | --- |"]
        for rank, item in enumerate(self.items, start=1):
            lines.append(
                f"| {rank} | `{item.feature}` | {item.importance:.4f} | {item.std:.4f} |"
            )
        return "\n".join(lines) + "\n"


def _as_matrix(X: Any) -> tuple[np.ndarray, list[str] | None]:
    """Return (float matrix, column names) for arrays or DataFrames."""
    columns = None
    if hasattr(X, "columns"):
        columns = [str(c) for c in X.columns]
        matrix = np.asarray(X.to_numpy(), dtype=float)
    else:
        matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {matrix.shape}")
    return matrix, columns


def _resolve_names(
    feature_names: Sequence[str] | None,
    columns: list[str] | None,
    n_features: int,
) -> list[str]:
    names = list(feature_names) if feature_names is not None else columns
    if names is None:
        names = [f"f{i}" for i in range(n_features)]
    if len(names) != n_features:
        raise ValueError(
            f"expected {n_features} feature names, got {len(names)}"
        )
    return [str(name) for name in names]


def _unwrap(model: Any) -> Any:
    """Return the underlying estimator of a quant.ml BaseModel wrapper."""
    return getattr(model, "_model", model)


class _DelegatingEstimator:
    """Minimal sklearn-compatible shim (no sklearn import at module import)."""

    def __init__(self, model: Any):
        self._delegate = model

    def fit(self, X, y):  # pragma: no cover - delegation only
        self._delegate.fit(X, y)
        return self

    def predict(self, X):
        return self._delegate.predict(X)

    def score(self, X, y):
        estimator = _unwrap(self._delegate)
        score = getattr(estimator, "score", None)
        if callable(score):
            return score(X, y)
        # Fallback: R² so permutation importance works for non-sklearn models
        # (e.g. torch MLPs wrapped by quant.ml.models.BaseModel).
        preds = np.asarray(self._delegate.predict(X), dtype=float).ravel()
        target = np.asarray(y, dtype=float).ravel()
        ss_res = float(np.sum((target - preds) ** 2))
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _sorted_items(
    importances: Iterable[float],
    names: Sequence[str],
    stds: Iterable[float] | None = None,
) -> list[FeatureAttribution]:
    std_list = list(stds) if stds is not None else [0.0] * len(names)
    items = [
        FeatureAttribution(
            feature=str(name),
            importance=float(abs(value)),
            std=float(abs(std_list[i]) if i < len(std_list) else 0.0),
        )
        for i, (name, value) in enumerate(zip(names, importances, strict=False))
    ]
    items.sort(key=lambda item: item.importance, reverse=True)
    return items


def _intrinsic_items(estimator: Any, names: Sequence[str]) -> list[FeatureAttribution] | None:
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        coef = getattr(estimator, "coef_", None)
        if coef is None:
            return None
        importances = np.asarray(coef, dtype=float)
        if importances.ndim > 1:
            importances = np.mean(np.abs(importances), axis=0)
    values = np.asarray(importances, dtype=float).ravel()
    if values.size != len(names):
        return None
    return _sorted_items(values, names)


def _permutation_items(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    names: Sequence[str],
    n_repeats: int,
    random_state: int,
) -> tuple[list[FeatureAttribution], float | None] | None:
    try:
        from sklearn.inspection import permutation_importance
    except Exception:
        return None

    estimator = _unwrap(model)
    if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
        return None
    adapter = _DelegatingEstimator(model)
    result = permutation_importance(
        adapter,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    items = _sorted_items(result.importances_mean, names, result.importances_std)
    score = None
    try:
        score = float(adapter.score(X, y))
    except Exception:
        score = None
    return items, score


def _shap_items(
    model: Any,
    X: np.ndarray,
    names: Sequence[str],
    sample_size: int | None,
) -> list[FeatureAttribution] | None:
    try:
        import shap  # type: ignore
    except Exception:
        return None
    estimator = _unwrap(model)
    try:
        explainer = shap.Explainer(estimator, X)
        values = explainer(X if sample_size is None else X[:sample_size]).values
    except Exception:
        return None
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:  # (n_samples, n_features, n_outputs)
        values = values.mean(axis=2)
    if values.ndim != 2 or values.shape[1] != len(names):
        return None
    return _sorted_items(np.mean(np.abs(values), axis=0), names)


def explain_model(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    feature_names: Sequence[str] | None = None,
    method: str = "auto",
    n_repeats: int = 5,
    random_state: int = 0,
    sample_size: int | None = None,
) -> ModelAttribution:
    """Explain a fitted model's feature importances.

    Args:
        model: a ``quant.ml`` ``BaseModel`` wrapper or a raw sklearn estimator.
        X: feature matrix (ndarray or DataFrame; DataFrame columns become names).
        y: target vector; required for permutation/SHAP-based methods.
        method: ``"auto"``, ``"shap"``, ``"permutation"`` or ``"intrinsic"``.
    """
    matrix, columns = _as_matrix(X)
    names = _resolve_names(feature_names, columns, matrix.shape[1])
    target = None if y is None else np.asarray(y, dtype=float).ravel()
    notes: str | None = None

    requested = method or "auto"
    if requested not in {"auto", "shap", "permutation", "intrinsic"}:
        raise ValueError(
            f"unknown attribution method {requested!r}; expected auto/shap/"
            "permutation/intrinsic"
        )

    if requested in {"auto", "shap"} and target is not None:
        items = _shap_items(model, matrix, names, sample_size)
        if items is not None:
            return ModelAttribution(
                method="shap",
                items=items,
                n_samples=int(matrix.shape[0]),
                n_features=int(matrix.shape[1]),
            )
        if requested == "shap":
            notes = "shap unavailable for this estimator; no attribution produced"
            return ModelAttribution(
                method="unavailable",
                items=[],
                n_samples=int(matrix.shape[0]),
                n_features=int(matrix.shape[1]),
                notes=notes,
            )

    if requested in {"auto", "permutation"} and target is not None:
        permuted = _permutation_items(
            model, matrix, target, names, n_repeats, random_state
        )
        if permuted is not None:
            items, score = permuted
            return ModelAttribution(
                method="permutation",
                items=items,
                n_samples=int(matrix.shape[0]),
                n_features=int(matrix.shape[1]),
                score=score,
            )
        if requested == "permutation":
            raise ValueError("permutation importance requires a scikit-learn estimator")

    intrinsic = _intrinsic_items(_unwrap(model), names)
    if intrinsic is not None:
        return ModelAttribution(
            method="intrinsic",
            items=intrinsic,
            n_samples=int(matrix.shape[0]),
            n_features=int(matrix.shape[1]),
            notes=notes or "permutation needs labels; used intrinsic importances",
        )

    return ModelAttribution(
        method="unavailable",
        items=[],
        n_samples=int(matrix.shape[0]),
        n_features=int(matrix.shape[1]),
        notes="no attribution method available for this model",
    )


def default_attribution_path(*, root: Path | str | None = None) -> Path:
    """Conventional report location: ``<factor_root>/attribution.json``."""
    if root is not None:
        return Path(root) / "attribution.json"
    env = os.environ.get("QUANT_FACTOR_ROOT")
    if env:
        return Path(env) / "attribution.json"
    from quant.data.factor_store import DEFAULT_FACTOR_ROOT

    return Path(DEFAULT_FACTOR_ROOT) / "attribution.json"


def write_attribution_report(
    attribution: ModelAttribution,
    path: Path | str | None = None,
    *,
    also_markdown: bool = True,
    title: str = "模型因子贡献归因",
) -> list[Path]:
    """Write the attribution as JSON (and optionally Markdown)."""
    target = Path(path) if path is not None else default_attribution_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        **attribution.to_dict(),
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    written = [target]
    if also_markdown:
        markdown_path = target.with_suffix(".md")
        markdown_path.write_text(attribution.to_markdown(title), encoding="utf-8")
        written.append(markdown_path)
    return written


def load_attribution_report(*, root: Path | str | None = None) -> dict[str, Any]:
    """Read the attribution report; missing/corrupt files degrade to empty."""
    empty = {"generated_at": None, "method": None, "items": [], "notes": None}
    path = default_attribution_path(root=root)
    if not path.exists():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return empty
    if not isinstance(payload, dict):
        return empty
    payload.setdefault("generated_at", None)
    payload.setdefault("method", None)
    payload.setdefault("items", [])
    return payload


__all__ = [
    "FeatureAttribution",
    "ModelAttribution",
    "default_attribution_path",
    "explain_model",
    "write_attribution_report",
    "load_attribution_report",
]
