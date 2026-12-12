"""Regression tests for advanced mining purged CV scoring."""
from __future__ import annotations

import pandas as pd

from quant.services.advanced_mining.purged_cv import purged_kfold_cv_score


def test_cv_score_returns_zero_summary_when_no_fold_is_large_enough() -> None:
    factor_panel = pd.DataFrame({"factor": range(15)})
    forward_returns = pd.DataFrame({"return": range(15)})

    result = purged_kfold_cv_score(
        factor_panel,
        forward_returns,
        n_splits=3,
    )

    assert result == {"mean": 0.0, "std": 0.0, "scores": [], "n_folds": 0}
