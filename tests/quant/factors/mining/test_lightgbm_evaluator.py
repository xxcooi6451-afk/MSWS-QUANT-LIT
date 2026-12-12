"""OOF-only incremental evaluation for batches of GP candidates."""

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.evaluation.lightgbm_evaluator import (
    LightGBMEvaluator,
)


def _series(values, name):
    dates = pd.date_range("2025-01-02", periods=6, freq="B")
    index = pd.MultiIndex.from_product(
        [dates, ["A", "B", "C", "D"]], names=["date", "symbol"]
    )
    return pd.Series(np.asarray(values, dtype=float), index=index, name=name)


def _inputs():
    baseline = _series(np.tile([1, 2, 3, 4], 6), "baseline")
    returns = _series(np.tile([0.01, 0.02, 0.03, 0.04], 6), "returns")
    candidate = baseline.rename("candidate")
    return candidate, baseline, returns


def test_identical_candidate_has_no_incremental_value():
    candidate, baseline, returns = _inputs()
    evaluator = LightGBMEvaluator(
        baseline,
        returns,
        development_end="2025-01-31",
        baseline_is_oof=True,
    )

    metrics = evaluator.evaluate(candidate, candidate_id="copy")

    assert metrics.candidate_rank_ic == pytest.approx(1)
    assert metrics.conditional_rank_ic == pytest.approx(0)
    assert metrics.incremental_rank_ic == pytest.approx(0)
    assert metrics.n_dates == 6
    assert evaluator.trial_records_[0]["candidate_id"] == "copy"


def test_evaluator_rejects_non_oof_baseline_predictions():
    _, baseline, returns = _inputs()

    with pytest.raises(ValueError, match="OOF"):
        LightGBMEvaluator(
            baseline,
            returns,
            development_end="2025-01-31",
            baseline_is_oof=False,
        )


def test_evaluator_rejects_holdout_rows_instead_of_reading_them():
    candidate, baseline, returns = _inputs()
    evaluator = LightGBMEvaluator(
        baseline,
        returns,
        development_end="2025-01-03",
        baseline_is_oof=True,
    )

    with pytest.raises(ValueError, match="development_end"):
        evaluator.evaluate(candidate)


def test_batch_evaluation_records_the_complete_trial_family():
    candidate, baseline, returns = _inputs()
    evaluator = LightGBMEvaluator(
        baseline,
        returns,
        development_end="2025-01-31",
        baseline_is_oof=True,
    )

    results = evaluator.evaluate_batch({
        "first": candidate,
        "second": candidate * -1,
    })

    assert set(results) == {"first", "second"}
    assert len(evaluator.trial_records_) == 2
    assert {r["trial_family"] for r in evaluator.trial_records_} == {
        "lightgbm_oof_increment"
    }
