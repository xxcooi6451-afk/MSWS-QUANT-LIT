"""Machine-learning strategy framework.

Components:
  - :mod:`quant.ml.features`  — PIT-safe feature matrices from the factor panel
  - :mod:`quant.ml.models`    — pluggable model registry (sklearn + torch)
  - :mod:`quant.ml.dataset`   — labels and purged walk-forward windows
  - :mod:`quant.ml.validation` — date-level purged CV for panel samples
  - :mod:`quant.ml.strategy`  — end-to-end ML selection strategy
  - :mod:`quant.ml.attribution` — SHAP/permutation/intrinsic factor attribution
  - :mod:`quant.ml.integration` — production portfolio-engine execution
"""

from __future__ import annotations

from .attribution import (
    FeatureAttribution,
    ModelAttribution,
    explain_model,
    write_attribution_report,
)
from .dataset import (
    build_dataset,
    make_labels,
    purged_train_index,
)
from .features import FeatureBuilder, build_feature_frame
from .integration import run_ml_backtest
from .models import (
    MODEL_REGISTRY,
    BaseModel,
    available_models,
    create_model,
)
from .strategy import (
    MLSelectionConfig,
    MLSelectionStrategy,
    create_ml_strategy,
)
from .validation import purged_walk_forward_splits

__all__ = [
    "FeatureBuilder",
    "build_feature_frame",
    "BaseModel",
    "MODEL_REGISTRY",
    "available_models",
    "create_model",
    "build_dataset",
    "make_labels",
    "purged_train_index",
    "purged_walk_forward_splits",
    "MLSelectionConfig",
    "MLSelectionStrategy",
    "create_ml_strategy",
    "run_ml_backtest",
    "FeatureAttribution",
    "ModelAttribution",
    "explain_model",
    "write_attribution_report",
]
