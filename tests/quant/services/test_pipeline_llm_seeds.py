"""LLM proposals flow into the ensemble GP branch and the mining pipeline."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quant.common.reproducibility import TrialLedger
from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
from quant.services.advanced_mining.gp_search import GPConfig, GPFactorMiner
from quant.services.advanced_mining.llm_proposer import (
    FactorProposal,
    FactorProposer,
    ProposalConfig,
)
from quant.services.advanced_mining.pipeline import run_advanced_factor_mining


def _panel(
    n_dates: int = 200, n_symbols: int = 6, seed: int = 29
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 * np.exp(
            np.cumsum(
                rng.normal(0.0004, 0.018, (n_dates, n_symbols)), axis=0
            )
        ),
        index=dates,
        columns=symbols,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.4, (n_dates, n_symbols)), index=dates, columns=symbols
    )
    return {"close": close, "volume": volume}


def test_legacy_gp_seed_expressions_enter_population():
    panel = _panel()
    returns = panel["close"].pct_change(1).shift(-1)
    miner = GPFactorMiner(
        panel,
        returns,
        GPConfig(
            population_size=6,
            generations=1,
            seed_expressions=["ts_mean(close, 10)", "not_a_valid_expression("],
        ),
    )
    miner.initialize_population()

    assert len(miner.population) == 6
    assert str(miner.population[0].expression) == "ts_mean(close, n=10)"

    # the seed must actually evaluate, not silently score zero
    miner.evaluate_population(n_jobs=1)
    assert miner.population[0].metrics is not None
    assert miner.population[0].metrics.error is None


def test_pipeline_forwards_explicit_gp_seeds(monkeypatch):
    captured: dict = {}

    def fake_run_all(self, **kwargs):
        captured.update(kwargs)
        self.results = {}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    panel = _panel()

    result = run_advanced_factor_mining(
        panel,
        panel["close"].pct_change(1).shift(-1),
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        gp_seed_expressions=["ts_mean(close, 10)"],
    )

    assert captured["gp"]["seed_expressions"] == ["ts_mean(close, 10)"]
    assert result["gp_seed_expressions"] == ["ts_mean(close, 10)"]
    assert result["gp_seed_source"] is None


def test_pipeline_auto_proposes_seeds_with_injected_proposer(monkeypatch):
    captured: dict = {}

    def fake_run_all(self, **kwargs):
        captured.update(kwargs)
        self.results = {}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    panel = _panel()

    def fake_llm(_messages):
        return json.dumps(
            {"proposals": [{"expression": "ts_zscore(close, 20)", "rationale": "x"}]}
        )

    result = run_advanced_factor_mining(
        panel,
        panel["close"].pct_change(1).shift(-1),
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        proposer=FactorProposer(llm_call=fake_llm),
        proposal_config=ProposalConfig(min_icir=0.0, max_seed=2),
    )

    seeds = captured["gp"]["seed_expressions"]
    assert "ts_zscore(close, 20)" in seeds
    assert result["gp_seed_source"] == "llm"
    assert result["gp_seed_expressions"] == seeds


def test_pipeline_falls_back_when_llm_unavailable(monkeypatch):
    captured: dict = {}

    def fake_run_all(self, **kwargs):
        captured.update(kwargs)
        self.results = {}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    panel = _panel()

    def boom(_messages):
        raise RuntimeError("no api key")

    result = run_advanced_factor_mining(
        panel,
        panel["close"].pct_change(1).shift(-1),
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        proposer=FactorProposer(llm_call=boom),
        proposal_config=ProposalConfig(min_icir=0.0, max_seed=3),
    )

    assert result["gp_seed_source"] == "fallback"
    assert result["gp_seed_expressions"]
    assert any("LLM proposals unavailable" in w for w in result["warnings"])


def test_every_valid_proposal_enters_family_even_when_not_seeded(monkeypatch):
    ledger = TrialLedger("advanced_mining_gp")
    ledger.record("ts_mean(close, 2)", source="gp", p_value=0.01)

    def fake_run_all(self, **_kwargs):
        self.results = {"gp": {"trial_ledger": ledger.to_dict()}}
        return self.results

    def no_factors(_self, top_k=20):
        assert top_k == 20
        return []

    class StubProposer:
        config = ProposalConfig(max_seed=1)
        last_error = None

        def propose(self):
            return [
                FactorProposal("close", source="llm"),
                FactorProposal("volume * -1.0", source="fallback"),
                FactorProposal("close", error="invalid", source="llm"),
            ]

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(EnsembleFactorMiner, "get_best_factors", no_factors)
    monkeypatch.setattr(
        "quant.services.advanced_mining.pipeline.screen_proposals",
        lambda proposals, *_args, **_kwargs: proposals[:1],
    )
    panel = _panel()

    result = run_advanced_factor_mining(
        panel,
        panel["close"].pct_change(1).shift(-1),
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        proposer=StubProposer(),
    )

    assert result["gp_seed_expressions"] == ["close"]
    assert len(result["proposal_hypotheses"]) == 2
    trial_ledger = result["trial_ledger"]
    assert trial_ledger["coverage_status"] == "complete"
    assert trial_ledger["n_trials"] == 3
    assert trial_ledger["n_evaluations"] == 3
    by_expression = {
        trial["expression"]: trial for trial in trial_ledger["trials"]
    }
    assert by_expression["close"]["sources"] == ["llm"]
    assert by_expression["volume * -1.0"]["sources"] == ["fallback"]
