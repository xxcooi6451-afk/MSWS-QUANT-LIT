"""Regression tests for the curated factor-proposal prompt catalog."""
from __future__ import annotations

import pytest

from quant.services.advanced_mining.factor_prompt_catalog import (
    get_theme,
    list_theme_titles,
    load_themes,
    theme_extra_instructions,
)
from quant.services.advanced_mining.llm_proposer import FactorProposer, ProposalConfig


def test_prompt_catalog_contains_complete_distinct_themes():
    themes = load_themes()

    assert len(themes) == 20
    assert [theme.id for theme in themes] == list(range(1, 21))
    assert len({theme.title for theme in themes}) == len(themes)
    assert all(theme.body.strip() for theme in themes)
    assert list_theme_titles() == [(theme.id, theme.title) for theme in themes]
    assert "Theme focus (13." in theme_extra_instructions(13)


def test_prompt_catalog_rejects_unknown_theme():
    with pytest.raises(KeyError, match="theme id=0"):
        get_theme(0)


def test_proposer_injects_theme_and_extra_instructions():
    captured: list[dict[str, str]] = []

    def fake_llm(messages):
        captured.extend(messages)
        return '{"proposals":[{"expression":"ts_mean(close, 20)","rationale":"trend"}]}'

    proposals = FactorProposer(
        ProposalConfig(n_candidates=1, allow_fallback=False),
        llm_call=fake_llm,
    ).propose(theme_id=13, extra_instructions="Prefer liquid securities.")

    assert [proposal.expression for proposal in proposals] == ["ts_mean(close, 20)"]
    user_prompt = captured[1]["content"]
    assert "Theme focus (13." in user_prompt
    assert "Prefer liquid securities." in user_prompt
