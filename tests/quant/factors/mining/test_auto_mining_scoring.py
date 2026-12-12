"""Scoring and category inference in the auto-mining pipeline.

These three helpers decide what a mined factor is called, how it scores and
which letter grade it receives, yet none of them had any coverage.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library import FactorCategory, FactorMetrics
from quant.factors.mining.factor_library.auto_mining import AutoMiningPipeline


def _metrics(**overrides) -> FactorMetrics:
    base = {
        "icir": 0.0,
        "stability": 0.0,
        "p_value": 1.0,
        "decay_auc": 0.0,
        "turnover": 1.0,
    }
    base.update(overrides)
    return FactorMetrics(**base)


# --- _infer_category -------------------------------------------------------


def test_infer_category_maps_keywords():
    infer = AutoMiningPipeline._infer_category

    assert infer(None, "(ts_mean_20 close)") == FactorCategory.MOMENTUM
    assert infer(None, "(ts_rank_10 close)") == FactorCategory.MOMENTUM
    assert infer(None, "(ts_std_20 close)") == FactorCategory.VOLATILITY
    assert infer(None, "(neg turnover)") == FactorCategory.VOLUME_PRICE
    assert infer(None, "(ts_delta_5 close)") == FactorCategory.REVERSAL
    assert infer(None, "close") == FactorCategory.OTHER


def test_infer_category_is_case_insensitive_and_ordered():
    infer = AutoMiningPipeline._infer_category

    assert infer(None, "(TS_MEAN_20 CLOSE)") == FactorCategory.MOMENTUM
    # ts_zscore matches the momentum bucket before the volume keywords,
    # even when the expression also mentions volume.
    assert infer(None, "(ts_zscore_20 volume)") == FactorCategory.MOMENTUM


# --- _composite_score ------------------------------------------------------


def test_composite_score_saturates_at_one():
    score = AutoMiningPipeline._composite_score

    perfect = score(
        _metrics(icir=0.8, stability=1.0, decay_auc=1.0, turnover=0.0),
        oos_icir=0.5,
    )
    assert perfect == 1.0


def test_composite_score_is_zero_when_everything_is_poor():
    # turnover defaults to 1.0, so its "low is better" credit is also zero.
    assert AutoMiningPipeline._composite_score(_metrics()) == 0.0


def test_composite_score_applies_documented_weights():
    score = AutoMiningPipeline._composite_score

    # |ICIR| normalises against 0.8, so 0.4 is half credit -> 0.40 * 0.5.
    assert score(_metrics(icir=0.4)) == round(0.40 * 0.5, 4)
    # OOS ICIR normalises against 0.5 and carries 0.10.
    assert score(_metrics(), oos_icir=0.5) == round(0.10, 4)


def test_composite_score_clamps_out_of_range_inputs():
    score = AutoMiningPipeline._composite_score

    clamped = score(
        _metrics(icir=99.0, stability=9.0, decay_auc=9.0, turnover=-5.0),
        oos_icir=99.0,
    )
    assert clamped == 1.0


# --- _letter_grade ---------------------------------------------------------


def test_letter_grade_thresholds():
    grade = AutoMiningPipeline._letter_grade

    assert grade(_metrics(icir=0.6, stability=0.8, p_value=0.005)) == "A"
    assert grade(_metrics(icir=0.4, stability=0.6, p_value=0.03)) == "B"
    assert grade(_metrics(icir=0.2, p_value=0.05)) == "C"
    assert grade(_metrics(icir=0.1)) == "D"
    assert grade(_metrics(icir=0.01)) == "F"


def test_letter_grade_uses_absolute_icir():
    assert (
        AutoMiningPipeline._letter_grade(
            _metrics(icir=-0.6, stability=0.8, p_value=0.005)
        )
        == "A"
    )
