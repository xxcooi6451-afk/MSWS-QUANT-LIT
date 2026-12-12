"""Tests for the factor library module."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import contextlib

from quant.factors.mining.factor_library import (
    FactorCategory,
    FactorFormula,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
    FactorStatus,
    FactorStorage,
)
from quant.factors.mining.factor_library.code_gen import (
    FactorCodeGenerator,
    generate_factor_code,
)
from quant.factors.mining.factor_library.correlation import (
    FactorCorrelationFilter,
    compute_correlation_matrix,
    deduplicate_factors,
    find_redundant_pairs,
)
from quant.factors.mining.factor_library.lisp_eval import (
    evaluate_lisp_expression,
    parse,
    tokenize,
)
from quant.factors.mining.factor_library.reporting import (
    FactorReporter,
)
from quant.factors.mining.factor_library.scheduler import (
    FactorMaintenanceScheduler,
    RevalidationConfig,
    run_revalidation_job,
)

_WS_TMP = Path(__file__).resolve().parents[4] / ".test_artifacts"
_counter = {"n": 0}


def _fresh_db_path() -> Path:
    _WS_TMP.mkdir(parents=True, exist_ok=True)
    _counter["n"] += 1
    return _WS_TMP / ("factors_%d.db" % _counter["n"])


@pytest.fixture
def tmp_storage():
    db = _fresh_db_path()
    storage = FactorStorage(str(db))
    yield storage
    storage.close()
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()


@pytest.fixture
def sample_record():
    rec = FactorRecord(
        name="test_momentum",
        formula=FactorFormula(expression="ts_zscore(ts_mean(close, 20), 60)"),
        params=FactorParams(
            template_name="momentum", template_params={"fast": 20, "slow": 60}
        ),
        lineage=FactorLineage(source="gp_v2", generation=3, search_id="test_search"),
        category=FactorCategory.MOMENTUM,
        metrics=FactorMetrics(
            icir=0.55,
            stability=0.75,
            p_value=0.001,
            decay_auc=0.7,
            turnover=0.3,
            composite_score=0.8,
            grade="A",
        ),
    )
    rec.update_status()
    return rec


# --- Lisp evaluator ---


def test_tokenize_basic():
    assert tokenize("(neg close)") == ["(", "neg", "close", ")"]


def test_parse_nested():
    tree = parse("(neg (ts_mean_10 close))")
    assert tree == ["neg", ["ts_mean_10", "close"]]


def test_evaluate_leaf_feature():
    data = {"close": np.array([1.0, 2.0, 3.0])}
    out = evaluate_lisp_expression("close", data)
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])


def test_evaluate_unary_neg():
    data = {"close": np.array([1.0, 2.0, 3.0])}
    out = evaluate_lisp_expression("(neg close)", data)
    np.testing.assert_allclose(out, [-1.0, -2.0, -3.0])


def test_evaluate_rolling_mean():
    data = {"close": np.arange(1.0, 6.0)}
    out = evaluate_lisp_expression("(ts_mean_3 close)", data)
    assert np.isnan(out[0]) and np.isnan(out[1])
    np.testing.assert_allclose(out[2:], [2.0, 3.0, 4.0])


def test_evaluate_nested():
    data = {"close": np.arange(1.0, 6.0)}
    out = evaluate_lisp_expression("(neg (ts_mean_3 close))", data)
    np.testing.assert_allclose(out[2:], [-2.0, -3.0, -4.0])


def test_evaluate_binary_sub():
    data = {"close": np.array([5.0, 6.0]), "open": np.array([1.0, 2.0])}
    out = evaluate_lisp_expression("(sub close open)", data)
    np.testing.assert_allclose(out, [4.0, 4.0])


def test_evaluate_constant():
    data = {"close": np.array([1.0, 2.0])}
    out = evaluate_lisp_expression("2", data)
    np.testing.assert_allclose(out, [2.0, 2.0])


def test_evaluate_unknown_symbol_is_zero():
    data = {"close": np.array([1.0, 2.0])}
    out = evaluate_lisp_expression("nonexistent_feature", data)
    np.testing.assert_allclose(out, [0.0, 0.0])


# --- Models ---


def test_factor_id_is_deterministic():
    a = FactorRecord(formula=FactorFormula(expression="close"))
    b = FactorRecord(formula=FactorFormula(expression="close"))
    assert a.factor_id == b.factor_id
    assert len(a.factor_id) == 16


def test_status_strong():
    rec = FactorRecord(
        formula=FactorFormula(expression="close"),
        metrics=FactorMetrics(icir=0.6, stability=0.8, p_value=0.001),
    )
    rec.update_status()
    assert rec.status == FactorStatus.STRONG


def test_status_valid():
    rec = FactorRecord(
        formula=FactorFormula(expression="close"),
        metrics=FactorMetrics(icir=0.2, stability=0.6, p_value=0.03),
    )
    rec.update_status()
    assert rec.status == FactorStatus.VALID


def test_status_failed():
    rec = FactorRecord(
        formula=FactorFormula(expression="close"),
        metrics=FactorMetrics(icir=-0.1, stability=0.2, p_value=0.9),
    )
    rec.update_status()
    assert rec.status == FactorStatus.FAILED


def test_status_failed_on_low_stability_with_positive_icir():
    # Previously misclassified as WEAK; should be FAILED.
    rec = FactorRecord(
        formula=FactorFormula(expression="close"),
        metrics=FactorMetrics(icir=0.2, stability=0.1, p_value=0.5),
    )
    rec.update_status()
    assert rec.status == FactorStatus.FAILED


def test_status_decayed_is_reachable():
    # Positive ICIR but fast decay and moderate stability -> DECAYED.
    rec = FactorRecord(
        formula=FactorFormula(expression="close"),
        metrics=FactorMetrics(icir=0.25, stability=0.45, decay_auc=0.15, p_value=0.2),
    )
    rec.update_status()
    assert rec.status == FactorStatus.DECAYED


def test_record_roundtrip_dict(sample_record):
    d = sample_record.to_dict()
    restored = FactorRecord.from_dict(d)
    assert restored.factor_id == sample_record.factor_id
    assert restored.metrics.icir == sample_record.metrics.icir
    assert restored.status == sample_record.status


# --- Storage ---


def test_storage_save_get(tmp_storage, sample_record):
    tmp_storage.save(sample_record)
    got = tmp_storage.get(sample_record.factor_id)
    assert got is not None
    assert got.name == "test_momentum"
    assert got.metrics.icir == 0.55
    assert got.status == FactorStatus.STRONG


def test_storage_exists(tmp_storage, sample_record):
    assert not tmp_storage.exists(sample_record.factor_id)
    tmp_storage.save(sample_record)
    assert tmp_storage.exists(sample_record.factor_id)


def test_storage_list_and_filter(tmp_storage):
    for i in range(5):
        rec = FactorRecord(
            formula=FactorFormula(expression="close_%d" % i),
            metrics=FactorMetrics(icir=0.1 * i, stability=0.5, p_value=0.01),
        )
        rec.update_status()
        tmp_storage.save(rec)
    all_factors = tmp_storage.list_factors(limit=100)
    assert len(all_factors) == 5


def test_storage_strong_factors(tmp_storage, sample_record):
    tmp_storage.save(sample_record)
    strong = tmp_storage.get_strong_factors(limit=10)
    assert len(strong) >= 1
    assert all(f.status == FactorStatus.STRONG for f in strong)


def test_storage_statistics(tmp_storage, sample_record):
    tmp_storage.save(sample_record)
    stats = tmp_storage.get_statistics()
    assert stats["total"] == 1
    assert "strong" in stats["by_status"]


def test_storage_export_dataframe(tmp_storage, sample_record):
    tmp_storage.save(sample_record)
    df = tmp_storage.export_to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert "expression" in df.columns


# --- Code generation ---


@pytest.fixture
def market_data():
    np.random.seed(1)
    n = 120
    return {
        "close": np.cumprod(1 + np.random.randn(n) * 0.02) * 100,
        "open": np.cumprod(1 + np.random.randn(n) * 0.02) * 100,
        "high": np.cumprod(1 + np.random.randn(n) * 0.02) * 105,
        "low": np.cumprod(1 + np.random.randn(n) * 0.02) * 95,
        "volume": np.random.rand(n) * 1e6,
        "vwap": np.cumprod(1 + np.random.randn(n) * 0.02) * 100,
        "turnover": np.random.rand(n),
    }


CONSISTENCY_EXPRS = [
    "(neg close)",
    "(neg (ts_mean_10 close))",
    "(ts_delta_10 close)",
    "(ts_rank (ts_delta_10 (neg open)))",
    "(ts_delay_5 close)",
    "(ts_return_5 close)",
    "(div (sub close open) (ts_std_20 close))",
    "(cs_rank (ts_zscore_20 volume))",
    "(add (ts_mean_5 close) (mul 2 (ts_std_10 close)))",
    "(max (ts_max_20 high) (ts_min_20 low))",
]


@pytest.mark.parametrize("expr", CONSISTENCY_EXPRS)
def test_generated_code_matches_lisp(expr, market_data):
    out = generate_factor_code(expr, func_name="f")
    ns = {}
    exec(out["code"], ns)
    generated = np.asarray(ns["f"](market_data), dtype=float)
    reference = np.asarray(evaluate_lisp_expression(expr, market_data), dtype=float)
    mask = ~(np.isnan(generated) | np.isnan(reference))
    if mask.sum() == 0:
        pytest.skip(f"all-NaN comparison for {expr}")
    assert np.max(np.abs(generated[mask] - reference[mask])) < 1e-6


def test_generate_latex_nonempty():
    gen = FactorCodeGenerator()
    latex = gen.generate_latex("(neg (ts_mean_10 close))")
    assert "TSRANK" not in latex
    assert "MA" in latex or "mathrm" in latex
    assert len(latex) > 5


def test_generate_returns_both():
    out = generate_factor_code("(neg close)")
    assert {"expression", "code", "latex"}.issubset(out.keys())
    assert "def " in out["code"]


# --- Correlation dedup ---


def test_correlation_matrix_shape():
    a = np.arange(50.0)
    b = a * 2.0
    c = np.random.RandomState(0).randn(50)
    corr = compute_correlation_matrix({"a": a, "b": b, "c": c})
    assert corr.shape == (3, 3)
    assert abs(corr.loc["a", "b"] - 1.0) < 1e-9


def test_find_redundant_pairs():
    a = np.arange(50.0)
    b = -a
    c = np.random.RandomState(0).randn(50)
    corr = compute_correlation_matrix({"a": a, "b": b, "c": c})
    pairs = find_redundant_pairs(corr, threshold=0.8)
    keys = {(p.factor_a, p.factor_b) for p in pairs}
    assert ("a", "b") in keys


def test_dedup_keeps_best():
    base = np.cumprod(1 + np.random.RandomState(2).randn(150) * 0.02)
    factors = {
        "best": base,
        "dup": base * 1.0001,
        "mirror": -base,
        "independent": np.random.RandomState(5).randn(150),
    }
    scores = {"best": 0.9, "dup": 0.7, "mirror": 0.6, "independent": 0.5}
    res = deduplicate_factors(factors, scores, threshold=0.8)
    assert "best" in res.kept
    assert "independent" in res.kept
    assert "dup" in res.dropped
    assert "mirror" in res.dropped


def test_dedup_respects_incumbents():
    base = np.cumprod(1 + np.random.RandomState(3).randn(150) * 0.02)
    incumbents = {"existing_best": base}
    inc_scores = {"existing_best": 0.95}
    candidates = {"new_similar": base * 1.0001}
    cand_scores = {"new_similar": 0.7}
    flt = FactorCorrelationFilter(threshold=0.8)
    res = flt.select_representatives(
        candidates,
        cand_scores,
        incumbent_values=incumbents,
        incumbent_scores=inc_scores,
    )
    assert "new_similar" in res.dropped


# --- Reporting ---


def _populate(storage, n=5):
    records = []
    for i in range(n):
        icir = 0.1 + 0.15 * i
        rec = FactorRecord(
            formula=FactorFormula(
                expression="(neg (ts_mean_%d close))" % (5 + i),
                latex=r"$-\mathrm{MA}_{%d}(C)$" % (5 + i),
                code="def factor_%d(data):\n    return data['close']" % i,
            ),
            lineage=FactorLineage(source="gp_v2"),
            metrics=FactorMetrics(
                icir=icir,
                stability=0.5 + 0.05 * i,
                p_value=0.01,
                decay_auc=0.6,
                turnover=0.3,
                composite_score=min(icir, 0.9),
                grade="B",
            ),
        )
        rec.update_status()
        storage.save(rec)
        records.append(rec)
    return records


def test_reporter_factor_table(tmp_storage):
    _populate(tmp_storage, 5)
    rep = FactorReporter(tmp_storage)
    df = rep.factor_table(limit=10)
    assert len(df) == 5
    for col in ["expression", "latex", "code", "icir", "status"]:
        assert col in df.columns


def test_reporter_latex_and_code_present(tmp_storage):
    _populate(tmp_storage, 3)
    rep = FactorReporter(tmp_storage)
    df = rep.factor_table(limit=10)
    assert (df["latex"].str.len() > 0).all()
    assert df["code"].str.contains("def factor_").all()


def test_reporter_distributions(tmp_storage):
    _populate(tmp_storage, 4)
    rep = FactorReporter(tmp_storage)
    assert sum(rep.status_distribution().values()) == 4
    assert sum(rep.category_distribution().values()) == 4


def test_reporter_histogram(tmp_storage):
    _populate(tmp_storage, 6)
    rep = FactorReporter(tmp_storage)
    hist = rep.quality_histogram(bins=5)
    assert len(hist["counts"]) == 5
    assert sum(hist["counts"]) == 6


def test_reporter_validity_lists(tmp_storage):
    _populate(tmp_storage, 5)
    rep = FactorReporter(tmp_storage)
    lists = rep.validity_lists()
    assert {"strong", "valid", "weak", "decayed", "failed"} == set(lists)


def test_reporter_markdown_contains_formula_and_code(tmp_storage):
    _populate(tmp_storage, 3)
    rep = FactorReporter(tmp_storage)
    md = rep.to_markdown(top_n=5)
    assert "Factor Library Report" in md
    assert "```latex" in md


def test_reporter_html_self_contained(tmp_storage):
    _populate(tmp_storage, 3)
    rep = FactorReporter(tmp_storage)
    html = rep.to_html(top_n=5)
    assert html.startswith("<!doctype html>")
    assert "factor-table" in html or "因子列表" in html


def test_reporter_factor_detail(tmp_storage, sample_record):
    tmp_storage.save(sample_record)
    rep = FactorReporter(tmp_storage)
    detail = rep.factor_detail(sample_record.factor_id)
    assert detail is not None
    assert detail["expression"] == sample_record.formula.expression
    assert "metrics" in detail


# --- Checkpoint / resume ---


def test_expression_tree_from_lisp_roundtrip():
    from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
        ExpressionTree,
    )

    for expr in [
        "close",
        "(neg close)",
        "(neg (ts_mean_10 close))",
        "(add (ts_rank (ts_delta_10 close)) volume)",
    ]:
        tree = ExpressionTree.from_lisp(expr)
        # Round trip through __str__ should be structurally equivalent
        assert str(tree) == expr


def test_checkpoint_save_load():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch

    np.random.seed(5)
    dates = pd.date_range("2021-01-01", periods=120, freq="D")
    assets = ["A%03d" % i for i in range(15)]
    close = pd.DataFrame(
        np.cumprod(1 + np.random.randn(120, 15) * 0.02, axis=0) * 100,
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        np.random.randint(1e5, 1e6, (120, 15)), index=dates, columns=assets
    )
    fwd = pd.DataFrame(np.random.randn(120, 15) * 0.01, index=dates, columns=assets)
    panel = {"close": close, "volume": volume}

    tmpdir = _WS_TMP / "ckpt"
    tmpdir.mkdir(parents=True, exist_ok=True)
    ckpt = str(tmpdir / "cp.json")

    cfg1 = GPv2Config(
        population_size=20,
        max_generations=2,
        max_depth=3,
        n_jobs=1,
        checkpoint_path=ckpt,
        checkpoint_every=1,
    )
    s1 = GPv2UnifiedSearch(
        panel=panel, forward_returns=fwd, gp_config=cfg1, random_state=5
    )
    s1.search()
    assert os.path.exists(ckpt)

    cfg2 = GPv2Config(
        population_size=20,
        max_generations=4,
        max_depth=3,
        n_jobs=1,
        checkpoint_path=ckpt,
        checkpoint_every=1,
        resume_from_checkpoint=True,
    )
    s2 = GPv2UnifiedSearch(
        panel=panel, forward_returns=fwd, gp_config=cfg2, random_state=5
    )
    s2.search()
    gens = [h["generation"] for h in s2._searcher.history]
    assert gens == [0, 1, 2, 3]


# --- Scheduler / revalidation ---


def _sched_data(seed=21, n=300, m=12):
    np.random.seed(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = ["S%03d" % i for i in range(m)]
    close = pd.DataFrame(
        np.cumprod(1 + np.random.randn(n, m) * 0.02, axis=0) * 100,
        index=dates,
        columns=assets,
    )
    open_ = close.shift(1).fillna(close)
    high = pd.DataFrame(np.maximum(open_, close) * 1.01, index=dates, columns=assets)
    low = pd.DataFrame(np.minimum(open_, close) * 0.99, index=dates, columns=assets)
    volume = pd.DataFrame(np.random.rand(n, m) * 1e6, index=dates, columns=assets)
    vwap = (high + low + close) / 3.0
    factor_data = {
        "close": close,
        "volume": volume,
        "open": open_,
        "high": high,
        "low": low,
        "vwap": vwap,
        "turnover": volume * vwap,
    }
    signal = -close.rolling(5).mean().rank(axis=1, pct=True)
    fwd_good = pd.DataFrame(
        signal * 0.02 + np.random.randn(n, m) * 0.05, index=dates, columns=assets
    )
    fwd_dead = pd.DataFrame(
        -signal * 0.02 + np.random.randn(n, m) * 0.01, index=dates, columns=assets
    )
    return factor_data, fwd_good, fwd_dead


def _seed_stored_factor(storage):
    rec = FactorRecord(
        factor_id="sched_f1",
        name="sched",
        formula=FactorFormula(expression="(neg (ts_mean_5 close))"),
        lineage=FactorLineage(source="gp_v2"),
        category=FactorCategory.MOMENTUM,
        metrics=FactorMetrics(
            icir=0.6,
            stability=0.8,
            p_value=0.001,
            decay_auc=0.8,
            turnover=0.3,
            composite_score=0.7,
            grade="A",
        ),
        last_validated=pd.Timestamp("2021-01-01").to_pydatetime(),
    )
    rec.update_status()
    storage.save(rec)
    return rec


def test_scheduler_get_due_factors(tmp_storage):
    _seed_stored_factor(tmp_storage)
    sched = FactorMaintenanceScheduler(tmp_storage, RevalidationConfig(interval_days=1))
    due = sched.get_due_factors()
    assert len(due) == 1
    assert due[0].factor_id == "sched_f1"


def test_scheduler_run_cycle_updates_metrics(tmp_storage):
    _seed_stored_factor(tmp_storage)
    factor_data, fwd_good, _ = _sched_data()
    sched = FactorMaintenanceScheduler(tmp_storage, RevalidationConfig(interval_days=1))
    rep = sched.run_cycle(factor_data, fwd_good, force=True)
    assert rep.checked == 1
    assert rep.revalidated == 1
    rec = tmp_storage.get("sched_f1")
    assert rec.validation_count == 1
    assert len(rec.validation_history) == 1


def test_scheduler_detects_decay(tmp_storage):
    record = _seed_stored_factor(tmp_storage)
    record.metrics.icir = 100.0
    tmp_storage.save(record)
    factor_data, fwd_good, _ = _sched_data()
    sched = FactorMaintenanceScheduler(
        tmp_storage, RevalidationConfig(interval_days=1, decay_icir_drop=0.5)
    )
    sched.run_cycle(factor_data, fwd_good, force=True)
    rec = tmp_storage.get("sched_f1")
    # ICIR fell >50% -> DECAYED
    assert rec.status == FactorStatus.DECAYED


def test_scheduler_detects_failure(tmp_storage):
    _seed_stored_factor(tmp_storage)
    factor_data, _, fwd_dead = _sched_data()
    sched = FactorMaintenanceScheduler(tmp_storage, RevalidationConfig(interval_days=1))
    sched.run_cycle(factor_data, fwd_dead, force=True)
    rec = tmp_storage.get("sched_f1")
    assert rec.status == FactorStatus.FAILED


def test_scheduler_build_plan(tmp_storage):
    _seed_stored_factor(tmp_storage)
    sched = FactorMaintenanceScheduler(tmp_storage, RevalidationConfig(interval_days=1))
    plan = sched.build_plan()
    assert plan["due_count"] == 1
    assert "sched_f1" in plan["due_factor_ids"]
    assert plan["interval_days"] == 1


def test_scheduler_skips_without_data(tmp_storage):
    _seed_stored_factor(tmp_storage)
    sched = FactorMaintenanceScheduler(tmp_storage, RevalidationConfig(interval_days=1))
    rep = sched.run_cycle(force=True)  # no data
    assert rep.skipped == 1
    assert rep.revalidated == 0


def test_run_revalidation_job_entrypoint():
    db = _WS_TMP / "sched_job.db"
    storage = FactorStorage(str(db))
    _seed_stored_factor(storage)
    storage.close()

    factor_data, fwd_good, _ = _sched_data()
    result = run_revalidation_job(
        str(db), factor_data, fwd_good, RevalidationConfig(interval_days=0), force=True
    )
    assert result["revalidated"] == 1
    assert "checked" in result and "decayed" in result

    # cleanup
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()


# --- Extended metrics integration ---


def _panel_data(n=260, m=40, seed=7):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = ["A%03d" % i for i in range(m)]
    prices = np.cumprod(1 + rng.randn(n, m) * 0.02, axis=0) * 100
    close = pd.DataFrame(prices, index=dates, columns=assets)
    volume = pd.DataFrame(rng.randint(1e5, 1e6, (n, m)), index=dates, columns=assets)
    factor = -close.rolling(10).mean()
    fwd = (-0.6 * factor.pct_change()) + rng.randn(n, m) * 0.008
    return close, volume, pd.DataFrame(fwd, index=dates, columns=assets)


def test_pipeline_computes_extended_metrics():
    close, volume, fwd = _panel_data()
    panel = {"close": close, "volume": volume}

    from quant.factors.mining.factor_library.auto_mining import (
        AutoMiningPipeline,
        MiningConfig,
    )

    base = _WS_TMP / "ext"
    base.mkdir(parents=True, exist_ok=True)
    pipe = AutoMiningPipeline(
        MiningConfig(db_path=str(base / "ext.db"), results_dir=str(base / "res"))
    )
    try:
        index = close.index
        factor_data = pipe._get_factor_data(panel, index)
        exprs = ["(neg (ts_mean_10 close))", "(ts_rank_20 close)"]
        series_map = {e[:32]: pipe._series_for(e, factor_data) for e in exprs}
        series_map = {k: v for k, v in series_map.items() if v is not None}
        crowd_panel = pd.DataFrame(series_map)

        ext = pipe._compute_extended_metrics(
            exprs[0],
            panel,
            fwd,
            index,
            crowding_panel=crowd_panel,
            factor_name=exprs[0][:32],
        )

        # Core extended metrics should be present and finite
        for key in (
            "long_short_return",
            "max_drawdown",
            "var_95",
            "cvar_95",
            "beta_neutral_ic",
            "turnover_capacity",
        ):
            assert key in ext, f"missing {key}"
            assert np.isfinite(ext[key])
        assert ext.get("tiered_returns")
        assert ext["crowding_score"] >= 0
    finally:
        pipe.close()
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(base / "ext.db") + suffix)
            if p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


def test_extended_metrics_can_be_disabled():
    from quant.factors.mining.factor_library.auto_mining import MiningConfig

    assert MiningConfig().extended_metrics is True
    assert MiningConfig(extended_metrics=False).extended_metrics is False


# --- Multiple-testing correction (F5) ---


def _make_candidates(pvals):
    return [
        {"expression": "(neg close_%d)" % i, "p_value": pv, "passes_validation": True}
        for i, pv in enumerate(pvals)
    ]


def _correction_pipeline():
    from quant.factors.mining.factor_library.auto_mining import (
        AutoMiningPipeline,
        MiningConfig,
    )

    base = _WS_TMP / "correct"
    base.mkdir(parents=True, exist_ok=True)
    pipe = AutoMiningPipeline(
        MiningConfig(db_path=str(base / "corr.db"), results_dir=str(base / "res"))
    )
    return pipe, base


def test_bh_fdr_correction_adjusts_pvalues():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
        MiningTask,
    )

    pipe, base = _correction_pipeline()
    try:
        cfg = MiningConfig(correction_method="bh_fdr", correction_alpha=0.05)
        task = MiningTask(config=cfg)
        out = pipe._apply_multiple_testing_correction(
            task, _make_candidates([0.001, 0.01, 0.03, 0.04, 0.06, 0.5])
        )
        # Adjusted p-values are >= raw and capped at 1
        for f in out:
            assert f["p_value"] >= f["p_value_raw"] - 1e-12
            assert f["p_value"] <= 1.0
        meta = task.metadata["correction"]
        assert meta["method"] == "bh_fdr"
        assert meta["n_tests"] == 6
        assert meta["n_survived"] == 2  # 0.001 and 0.01 survive
    finally:
        pipe.close()


def test_bonferroni_is_stricter_than_bh_fdr():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
        MiningTask,
    )

    pipe, base = _correction_pipeline()
    try:
        pvals = [0.001, 0.01, 0.03, 0.04, 0.06]
        t_bh = MiningTask(config=MiningConfig(correction_method="bh_fdr"))
        t_bf = MiningTask(config=MiningConfig(correction_method="bonferroni"))
        bh = pipe._apply_multiple_testing_correction(t_bh, _make_candidates(pvals))
        bf = pipe._apply_multiple_testing_correction(t_bf, _make_candidates(pvals))
        bh_kept = sum(1 for f in bh if f["correction_passed"])
        bf_kept = sum(1 for f in bf if f["correction_passed"])
        assert bf_kept <= bh_kept
    finally:
        pipe.close()


def test_correction_drop_mode_filters_candidates():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
        MiningTask,
    )

    pipe, base = _correction_pipeline()
    try:
        cfg = MiningConfig(correction_method="bh_fdr", drop_failed_correction=True)
        task = MiningTask(config=cfg)
        out = pipe._apply_multiple_testing_correction(
            task, _make_candidates([0.001, 0.01, 0.03, 0.04, 0.06, 0.5])
        )
        assert len(out) == 2
        assert all(f["correction_passed"] for f in out)
        assert task.metadata["correction"]["dropped"] is True
    finally:
        pipe.close()


def test_correction_disabled_passes_through():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
        MiningTask,
    )

    pipe, base = _correction_pipeline()
    try:
        task = MiningTask(config=MiningConfig(correction_method="none"))
        cands = _make_candidates([0.001, 0.5])
        out = pipe._apply_multiple_testing_correction(task, cands)
        assert len(out) == 2
        assert [f["p_value"] for f in out] == [0.001, 0.5]
        assert task.metadata["correction"]["method"] == "none"
    finally:
        pipe.close()


def test_correction_survives_unknown_method():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
        MiningTask,
    )

    pipe, base = _correction_pipeline()
    try:
        task = MiningTask(config=MiningConfig(correction_method="bogus"))
        out = pipe._apply_multiple_testing_correction(
            task, _make_candidates([0.01, 0.02])
        )
        # Unknown method must not crash; candidates pass through
        assert len(out) == 2
        assert "correction" in task.metadata
    finally:
        pipe.close()


# --- Template bridge (F3) ---


def _template_data(n=150, seed=3):
    np.random.seed(seed)
    return {
        "close": np.cumprod(1 + np.random.randn(n) * 0.02) * 100,
        "volume": np.random.rand(n) * 1e6,
        "open": np.cumprod(1 + np.random.randn(n) * 0.02) * 100,
    }


def test_translate_simple_lag():
    from quant.factors.mining.factor_library.template_bridge import (
        translate_template_expression,
    )

    out = translate_template_expression("close_t / close_{t-n} - 1", {"n": 10})
    assert out == "(sub (div close (ts_delay_10 close)) 1)"


def test_translate_rolling_and_cs():
    from quant.factors.mining.factor_library.template_bridge import (
        translate_template_expression,
    )

    assert (
        translate_template_expression("ts_corr(close, volume, n)", {"n": 20})
        == "(ts_corr_20 close volume)"
    )
    assert (
        translate_template_expression("cs_rank(ts_returns(close, n), 1)", {"n": 5})
        == "(cs_rank (ts_return_5 close))"
    )


def test_translate_conditional():
    from quant.factors.mining.factor_library.template_bridge import (
        translate_template_expression,
    )

    out = translate_template_expression(
        "if(volume > ts_mean(volume, n), close_t / close_{t-n} - 1, 0)", {"n": 20}
    )
    assert out.startswith("(if ")
    assert "ts_mean_20" in out and "ts_delay_20" in out


def test_all_registry_templates_translate():
    from quant.factors.mining.factor_library.template_bridge import (
        templates_to_lisp,
    )

    out = templates_to_lisp()
    assert len(out) == 10
    for name, lisp in out.items():
        assert lisp.startswith("("), name


def test_translated_templates_evaluate():
    from quant.factors.mining.factor_library.lisp_eval import (
        evaluate_lisp_expression,
    )
    from quant.factors.mining.factor_library.template_bridge import (
        templates_to_lisp,
    )

    data = _template_data()
    for name, lisp in templates_to_lisp().items():
        values = evaluate_lisp_expression(lisp, data)
        assert np.asarray(values).shape == (len(data["close"]),), name
        # At least some values must be finite
        assert np.isfinite(values).sum() > 0, name


def test_template_names_subset():
    from quant.factors.mining.factor_library.template_bridge import (
        templates_to_lisp,
    )

    out = templates_to_lisp(["momentum", "vp_corr"])
    assert set(out) == {"momentum", "vp_corr"}


def test_seeder_injects_template_seeds_when_enabled():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    cfg = GPv2Config(
        population_size=20, max_generations=2, max_depth=3, n_jobs=1, use_templates=True
    )
    searcher = GPv2Search(cfg)
    assert len(searcher.seeder.seed_expressions) == 10
    pop = searcher.seeder.generate_population(20)
    assert len(pop) == 20
    exprs = [str(t) for t in pop]
    template_like = [
        e for e in exprs if "ts_delay" in e or "ts_corr" in e or "ts_beta" in e
    ]
    assert template_like, "expected template-derived individuals"


def test_seeder_has_no_seeds_when_disabled():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    cfg = GPv2Config(
        population_size=10,
        max_generations=2,
        max_depth=3,
        n_jobs=1,
        use_templates=False,
    )
    searcher = GPv2Search(cfg)
    assert searcher.seeder.seed_expressions in (None, [])


def test_seeder_template_subset_seeds():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    cfg = GPv2Config(
        population_size=10,
        max_generations=2,
        max_depth=3,
        n_jobs=1,
        use_templates=True,
        template_names=["momentum", "vp_corr"],
    )
    searcher = GPv2Search(cfg)
    assert len(searcher.seeder.seed_expressions) == 2


def test_lisp_eval_supports_ts_corr_and_ts_beta():
    from quant.factors.mining.factor_library.lisp_eval import (
        evaluate_lisp_expression,
    )

    data = _template_data(n=80)
    corr = evaluate_lisp_expression("(ts_corr_20 close volume)", data)
    beta = evaluate_lisp_expression("(ts_beta_20 close volume)", data)
    assert np.isfinite(corr).sum() > 0
    assert np.isfinite(beta).sum() > 0


# --- In-search orthogonalisation (F4) ---


def _dedup_searcher(threshold=0.9):
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    return GPv2Search(
        GPv2Config(
            population_size=10,
            max_generations=2,
            max_depth=3,
            n_jobs=1,
            dedup_in_search=True,
            dedup_threshold=threshold,
        )
    )


def test_dedup_elites_removes_correlated_and_mirror():
    searcher = _dedup_searcher()
    base = np.cumprod(1 + np.random.RandomState(1).randn(120) * 0.02)
    searcher._last_factor_values = [
        base,
        base * 1.0001,
        base + 1e-9,
        -base,
        np.random.RandomState(9).randn(120),
    ]
    searcher.fitness_values = [[0.9], [0.7], [0.8], [0.6], [0.4]]
    kept = searcher._dedup_elites([0, 1, 2, 3, 4])
    assert 0 in kept  # highest scoring survives
    assert 4 in kept  # independent factor survives
    assert len(kept) < 5  # duplicates / mirror pruned


def test_dedup_elites_threshold_respected():
    searcher = _dedup_searcher(threshold=0.999)
    base = np.cumprod(1 + np.random.RandomState(2).randn(120) * 0.02)
    # Correlation well below the strict threshold -> nothing dropped
    searcher._last_factor_values = [base, np.random.RandomState(3).randn(120)]
    searcher.fitness_values = [[0.9], [0.8]]
    assert searcher._dedup_elites([0, 1]) == [0, 1]


def test_dedup_elites_handles_missing_values():
    searcher = _dedup_searcher()
    searcher._last_factor_values = None
    assert searcher._dedup_elites([0, 1, 2]) == [0, 1, 2]


def test_dedup_elites_never_raises_on_bad_shapes():
    searcher = _dedup_searcher()
    searcher._last_factor_values = [np.array([1.0]), np.array([2.0])]
    searcher.fitness_values = [[0.5], [0.4]]
    # Single-element series are skipped; input returned unchanged
    assert searcher._dedup_elites([0, 1]) == [0, 1]


# --- Distributed / cache switches (F6) ---


def test_vectorized_config_defaults_off():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
    )

    pipe, base = _correction_pipeline()
    try:
        vec = pipe._vectorized_config(MiningConfig())
        assert vec.use_ray is False
        assert vec.use_redis is False
    finally:
        pipe.close()


def test_vectorized_config_propagates_redis_settings():
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
    )

    pipe, base = _correction_pipeline()
    try:
        vec = pipe._vectorized_config(
            MiningConfig(
                use_ray=True,
                use_redis=True,
                redis_host="h",
                redis_port=1234,
                redis_db=2,
                n_jobs=4,
            )
        )
        assert vec.use_ray is True
        assert vec.use_redis is True
        assert vec.redis_host == "h"
        assert vec.redis_port == 1234
        assert vec.redis_db == 2
        assert vec.n_jobs == 4
    finally:
        pipe.close()


def test_vectorized_config_env_override(monkeypatch):
    from quant.factors.mining.factor_library.auto_mining import (
        MiningConfig,
    )

    pipe, base = _correction_pipeline()
    try:
        monkeypatch.setenv("VIBE_GP_USE_RAY", "1")
        assert pipe._vectorized_config(MiningConfig()).use_ray is True
        monkeypatch.setenv("VIBE_GP_USE_RAY", "0")
        assert pipe._vectorized_config(MiningConfig()).use_ray is False
    finally:
        pipe.close()


def test_env_flag_parsing():
    import os

    from quant.factors.mining.factor_library.auto_mining import AutoMiningPipeline

    for raw, expected in (
        ("1", True),
        ("true", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("", False),
    ):
        os.environ["VIBE_TEST_FLAG"] = raw
        assert AutoMiningPipeline._env_flag("VIBE_TEST_FLAG") is expected, raw
    os.environ.pop("VIBE_TEST_FLAG", None)
