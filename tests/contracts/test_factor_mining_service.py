"""Contracts for automatic factor mining and the merged factor catalog."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.factor_store import list_factors, store_factor
from quant.factors.mining import OPERATORS
from quant.services.factor_catalog import (
    factor_detail,
    list_factor_catalog,
    list_factor_leaderboard,
)
from quant.services.factor_mining import (
    build_candidate_operators,
    mine_generated_factors,
)


def _signal_panel() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2025-01-01", periods=180, freq="B")
    symbols = [f"stock_{i}" for i in range(8)]
    drifts = np.linspace(0.0005, 0.0035, len(symbols))

    close_data = {}
    volume_data = {}
    for symbol, drift in zip(symbols, drifts, strict=False):
        returns = rng.normal(drift, 0.0015, len(dates))
        close_data[symbol] = 100.0 * np.cumprod(1.0 + returns)
        volume_data[symbol] = rng.integers(1_000_000, 5_000_000, len(dates))

    close = pd.DataFrame(close_data, index=dates)
    volume = pd.DataFrame(volume_data, index=dates)
    forward_returns = close.pct_change(5).shift(-5)
    return {"close": close, "volume": volume}, forward_returns


def test_candidate_operators_cover_multiple_windows():
    candidates = build_candidate_operators(window_step=20)
    names = [candidate.name for candidate in candidates]

    assert "momentum_20" in names
    assert "momentum_25" in names
    assert any("mean_reversion" in n for n in names)
    assert any("vp_corr" in n for n in names)
    assert len(candidates) > len(OPERATORS)


def test_mine_generated_factors_persists_catalog_entries(tmp_path):
    panel, forward_returns = _signal_panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=5,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )

    assert result["ok"] is True
    assert result["saved_count"] > 0
    assert result["counts"]["strong"] + result["counts"]["watch"] > 0

    records = list_factors(root=tmp_path)
    assert records
    assert all(record.zoo == "generated" for record in records)
    generated = records[0]
    assert generated.meta["formula"]
    assert "def compute(panel):" in generated.meta["code"]
    assert generated.meta["effectiveness"] in ("strong", "watch", "invalid")
    assert "icir" in generated.meta["metrics"]


def test_mining_returns_ranked_diagnostics_for_all_candidates(tmp_path):
    panel, forward_returns = _signal_panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=3,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )

    evaluated = result["evaluated"]
    assert len(evaluated) > result["saved_count"]
    assert [item["rank"] for item in evaluated] == list(
        range(1, len(evaluated) + 1)
    )
    scores = [item["score"] for item in evaluated]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 100.0 for score in scores)
    assert all(item["validation_status"] in ("ok", "insufficient") for item in evaluated)
    assert all(
        {"coverage", "quantile_spread", "monotonicity", "turnover"}.issubset(
            item["metrics"]
        )
        for item in evaluated
    )

    selected_ids = {item["id"] for item in result["saved"]}
    assert selected_ids.issubset({item["id"] for item in evaluated})


def test_mined_factors_automatically_appear_in_catalog(tmp_path):
    panel, forward_returns = _signal_panel()
    mine_generated_factors(
        panel,
        forward_returns,
        max_factors=3,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )

    catalog = list_factor_catalog(category="generated", root=tmp_path)
    assert catalog["count"] > 0
    generated = catalog["factors"][0]
    assert generated["category"] == "generated"
    assert generated["generated"] is True
    assert generated["formula"]
    assert generated["effectiveness"] in ("strong", "watch", "invalid")
    assert isinstance(generated["metrics"]["icir"], float)


def test_generated_factor_leaderboard_sorts_by_score(tmp_path):
    panel, forward_returns = _signal_panel()
    mine_generated_factors(
        panel,
        forward_returns,
        max_factors=3,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )

    leaderboard = list_factor_leaderboard(root=tmp_path, limit=2)

    assert leaderboard["count"] <= 2
    scores = [entry["score"] for entry in leaderboard["factors"]]
    assert scores == sorted(scores, reverse=True)
    assert all(entry["category"] == "generated" for entry in leaderboard["factors"])
    assert all(entry["effectiveness"] in ("strong", "watch", "invalid") for entry in leaderboard["factors"])


def test_mining_persists_composite_score_and_validation_metrics(tmp_path):
    panel, forward_returns = _signal_panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=1,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )

    saved = result["saved"][0]
    records = {record.id: record for record in list_factors(root=tmp_path)}
    record = records[saved["name"]]
    persisted_metrics = record.meta["metrics"]

    assert record.meta["score"] == saved["score"]
    assert persisted_metrics["composite_score"] == saved["score"]
    assert persisted_metrics["validation_status"] in ("ok", "insufficient")
    assert persisted_metrics.get("train_n_periods", 1) > 0
    assert persisted_metrics["validation_n_periods"] > 0
    assert 0.0 <= persisted_metrics["turnover"] <= 1.0


def test_mining_applies_and_persists_preprocessing_recipe(tmp_path):
    panel, forward_returns = _signal_panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=1,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        preprocessing="winsorize+standardize",
        root=tmp_path,
    )

    saved = result["saved"][0]
    records = {record.id: record for record in list_factors(root=tmp_path)}
    record = records[saved["name"]]

    assert saved["preprocessing"] == "winsorize+standardize"
    assert record.meta["prep"] == "winsorize+standardize"
    assert record.meta["preprocessing"] == "winsorize+standardize"


def test_mining_rejects_unknown_preprocessing_recipe(tmp_path):
    panel, forward_returns = _signal_panel()

    with pytest.raises(ValueError, match="preprocessing"):
        mine_generated_factors(
            panel,
            forward_returns,
            preprocessing="invalid_step",
            root=tmp_path,
        )


def test_mining_persists_decay_diagnostics(tmp_path):
    panel, forward_returns = _signal_panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=1,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        holding_periods=(1, 5, 10, 20),
        root=tmp_path,
    )

    saved = result["saved"][0]
    records = {record.id: record for record in list_factors(root=tmp_path)}
    record = records[saved["name"]]
    decay = record.meta["decay"]

    assert saved["decay"]["periods"] == [1, 5, 10, 20]
    assert decay["periods"] == [1, 5, 10, 20]
    assert len(decay["ic_values"]) == 4
    assert decay["peak_period"] in [1, 5, 10, 20]
    assert "half_life_days" in decay


def test_factor_detail_returns_formula_code_and_metrics(tmp_path):
    panel, forward_returns = _signal_panel()
    mined = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=1,
        min_icir=0.15,
        max_pair_corr=1.0,
        window_step=20,
        root=tmp_path,
    )
    generated_id = mined["saved"][0]["id"]

    detail = factor_detail(generated_id, root=tmp_path)

    assert detail["id"] == generated_id
    assert detail["category"] == "generated"
    assert detail["formula"]
    assert "def compute(panel):" in detail["code"]
    assert detail["metrics"]["factor_name"]
    assert detail["effectiveness"] in ("strong", "watch", "invalid")


def test_builtin_factor_detail_returns_source_and_formula():
    detail = factor_detail("academic.hml")

    assert detail["category"] == "academic"
    assert detail["formula"]
    assert "def compute" in detail["code"]
    assert detail["generated"] is False


def test_unknown_factor_detail_raises():
    with pytest.raises(KeyError):
        factor_detail("generated.does_not_exist")


def test_factor_leaderboard_sorts_by_half_life(tmp_path):
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    columns = ["stock_a", "stock_b", "stock_c"]
    frame = pd.DataFrame(
        [[1.0, 2.0, 3.0]] * len(dates), index=dates, columns=columns
    )
    for name, half_life in (("short_factor", 5), ("long_factor", 20)):
        store_factor(
            "generated",
            name,
            frame,
            meta={
                "score": 50.0,
                "effectiveness": "watch",
                "formula": name,
                "decay": {"half_life_days": half_life},
            },
            root=tmp_path,
        )

    leaderboard = list_factor_leaderboard(
        root=tmp_path, sort_by="half_life"
    )

    names = [entry["name"] for entry in leaderboard["factors"]]
    assert names == ["long_factor", "short_factor"]
