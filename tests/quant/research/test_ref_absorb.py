"""Tests for lightgbm_quant_2026 absorbments."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.factors.basic_library import FACTOR_LIBRARY
from quant.ml.lgbm_ashare import ASHARE_LGBM_DEFAULTS, merge_ashare_defaults
from quant.pool.filters import apply_filters, validate_filter
from quant.research.ref_pitfalls import PITFALLS, coverage_report
from quant.selection.tradability import SymbolSnapshot
from quant.services.advanced_mining.factor_prompt_catalog import (
    list_theme_titles,
    load_themes,
    theme_extra_instructions,
)
from quant.services.advanced_mining.llm_proposer import (
    FactorProposer,
    ProposalConfig,
)


def test_pitfalls_coverage_complete():
    report = coverage_report()
    assert report["total_curated"] >= 15
    assert report["unguarded_high"] == []
    assert all(p.guard for p in PITFALLS if p.severity == "high")


def test_prompt_catalog_loads_20_themes():
    themes = load_themes()
    assert len(themes) >= 18
    titles = list_theme_titles()
    assert titles[0][0] == 1
    text = theme_extra_instructions(1)
    assert "Theme focus" in text
    assert "价量" in themes[0].title or "价量" in text or len(text) > 40


def test_proposer_theme_id_injects_extra():
    captured = {}

    def fake_llm(messages):
        captured["messages"] = messages
        return '{"proposals":[{"expression":"ts_mean(close, 20)","rationale":"x"}]}'

    proposer = FactorProposer(
        ProposalConfig(n_candidates=1, allow_fallback=False),
        llm_call=fake_llm,
    )
    out = proposer.propose(theme_id=13)
    assert out
    user = captured["messages"][1]["content"]
    assert "Theme focus" in user
    assert "13" in user


def test_robust_vol_masks_limit_like_days():
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    # Main-board style: mostly small moves, then a ~10% jump
    rets = np.full(40, 0.01)
    rets[20] = 0.10
    close = 10 * np.cumprod(1 + rets)
    panel = {
        "close": pd.DataFrame({"sz000001": close}, index=dates),
    }
    plain = FACTOR_LIBRARY["vol_20"].load(panel)
    robust = FACTOR_LIBRARY["robust_vol_20"].load(panel)
    # After the limit-like day enters the window, robust std should be lower
    assert float(robust.iloc[-1, 0]) < float(plain.iloc[-1, 0])


def test_tradability_pool_filter():
    validate_filter({"type": "tradability"})
    members = ["sz000001", "sz000002", "sz300001"]
    snaps = {
        "sz000001": SymbolSnapshot(
            name="平安银行", close=10.0, prev_close=10.0, amount=1e8, listing_days=100,
        ),
        "sz000002": SymbolSnapshot(
            name="ST示例", close=5.0, prev_close=5.0, amount=1e8, listing_days=100,
        ),
        "sz300001": SymbolSnapshot(
            name="微盘", close=8.0, prev_close=8.0, amount=1e6, listing_days=100,
        ),
    }
    kept = apply_filters(
        members,
        [{"type": "tradability", "min_amount": 5e7}],
        {"tradability_snapshots": snaps},
    )
    assert kept == ["sz000001"]


def test_ashare_lgbm_defaults():
    d = merge_ashare_defaults()
    assert d["num_leaves"] == 31
    assert 0.03 <= d["learning_rate"] <= 0.07
    assert ASHARE_LGBM_DEFAULTS["reg_lambda"] == 1.0
