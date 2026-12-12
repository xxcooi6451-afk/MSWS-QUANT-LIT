"""Tests for the hottest-concept scoring (pure, zero-network)."""
from __future__ import annotations

import pandas as pd
import pytest

from quant.sector.concept_heat import (
    ConceptHeatInput,
    ConceptHeatWeights,
    rank_hot_concepts,
)
from quant.sector.limit_stats import at_limit_masks, concept_limit_stats


def test_ranks_by_combined_heat_not_inflow_alone():
    concepts = [
        ConceptHeatInput(
            "BK1", "避险板块", net_inflow=100.0, limit_up_count=0, max_streak=0
        ),
        ConceptHeatInput(
            "BK2", "真热点", net_inflow=80.0, limit_up_count=6, max_streak=4
        ),
    ]
    ranked = rank_hot_concepts(concepts)
    # 单看资金流入会选 BK1；合成热度分应把有涨停效应的 BK2 排前。
    assert ranked[0].code == "BK2"
    assert ranked[0].rank == 1 and ranked[1].rank == 2
    assert ranked[0].score > ranked[1].score


def test_scores_are_bounded_and_minmax_normalized():
    ranked = rank_hot_concepts([
        ConceptHeatInput("A", net_inflow=0.0, limit_up_count=0, max_streak=0),
        ConceptHeatInput("B", net_inflow=10.0, limit_up_count=5, max_streak=5),
    ])
    best = next(h for h in ranked if h.code == "B")
    worst = next(h for h in ranked if h.code == "A")
    assert 0.0 <= worst.score <= 1.0
    assert best.score == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in best.components.values())


def test_single_concept_has_zero_score():
    ranked = rank_hot_concepts([
        ConceptHeatInput("A", net_inflow=999.0, limit_up_count=9, max_streak=9),
    ])
    assert len(ranked) == 1
    assert ranked[0].score == 0.0     # 无对照组，min-max 无区分度


def test_empty_input():
    assert rank_hot_concepts([]) == []


def test_ties_break_deterministically_by_inflow_then_code():
    ranked = rank_hot_concepts([
        ConceptHeatInput("B", net_inflow=50.0, limit_up_count=2, max_streak=1),
        ConceptHeatInput("A", net_inflow=50.0, limit_up_count=2, max_streak=1),
    ])
    assert [h.code for h in ranked] == ["A", "B"]


def test_weight_shift_changes_winner():
    concepts = [
        ConceptHeatInput("MONEY", net_inflow=100.0, limit_up_count=0),
        ConceptHeatInput("BOARD", net_inflow=0.0, limit_up_count=10),
    ]
    money_first = rank_hot_concepts(concepts, ConceptHeatWeights(1.0, 0.0, 0.0))
    assert money_first[0].code == "MONEY"
    board_first = rank_hot_concepts(concepts, ConceptHeatWeights(0.0, 1.0, 0.0))
    assert board_first[0].code == "BOARD"


@pytest.mark.parametrize("weights", [
    ConceptHeatWeights(0.0, 0.0, 0.0),
    ConceptHeatWeights(-1.0, 1.0, 1.0),
])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        rank_hot_concepts([ConceptHeatInput("A")], weights)


def test_end_to_end_from_limit_masks_to_ranking():
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    close = pd.DataFrame(
        {
            "600000": [10.0, 10.0, 11.0],   # 600000 limit-up on day3
            "600001": [10.0, 10.0, 11.0],   # 600001 limit-up on day3
            "600002": [10.0, 10.0, 10.0],   # flat
        },
        index=dates,
    )
    up, down = at_limit_masks(close)
    stats = concept_limit_stats(
        {"HOT": ["600000", "600001"], "COLD": ["600002"]}, up, down,
    )
    inputs = [
        ConceptHeatInput(code, code, net_inflow=inflow,
                         limit_up_count=stats[code]["limit_up_count"],
                         max_streak=stats[code]["max_streak"])
        for code, inflow in (("HOT", 10.0), ("COLD", 90.0))
    ]
    ranked = rank_hot_concepts(inputs)
    assert ranked[0].code == "HOT"
    assert ranked[0].limit_up_count == 2
