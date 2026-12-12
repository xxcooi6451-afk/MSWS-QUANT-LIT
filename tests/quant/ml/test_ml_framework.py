"""Tests for the ML strategy framework."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.ml.dataset import make_labels, purged_train_index
from quant.ml.features import FeatureBuilder, FeatureConfig, build_feature_frame
from quant.ml.models import TORCH, available_models, create_model
from quant.ml.strategy import create_ml_strategy


def _panel(n_days: int = 320, n_symbols: int = 8, seed: int = 17):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    syms = [f"S{i:02d}" for i in range(n_symbols)]
    base = 100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0)
    close = pd.DataFrame(base, index=dates, columns=syms).abs() + 10
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.005, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.005, close.shape))),
        "volume": pd.DataFrame(
            rng.integers(1_000_000, 10_000_000, close.shape), index=dates, columns=syms
        ),
    }
    panel["amount"] = panel["close"] * panel["volume"]
    panel["market_ret"] = pd.DataFrame(
        rng.normal(0, 0.01, (n_days, 1)), index=dates, columns=["MKT"]
    )
    panel["float_shares"] = pd.DataFrame(
        np.repeat(rng.uniform(1e8, 1e9, (1, n_symbols)), n_days, axis=0),
        index=dates, columns=syms,
    )
    panel["mktcap"] = panel["close"] * panel["float_shares"]
    return syms, panel, close


# -- models ------------------------------------------------------------------

def test_available_models_include_core() -> None:
    models = available_models()
    for m in ("ridge", "logistic", "gbm", "random_forest"):
        assert m in models, f"expected {m} in {models}"
    # MLP 依赖可选依赖 torch：可用时必须在册，不可用时必须不在册
    if TORCH:
        assert "mlp" in models, f"expected mlp in {models}"
    else:
        assert "mlp" not in models, f"mlp must be absent without torch: {models}"


def test_create_model_unknown_raises() -> None:
    with pytest.raises(KeyError):
        create_model("does_not_exist")


def test_ridge_fit_predict() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = X @ np.array([1.0, -0.5, 0.0, 0.3, 0.2]) + rng.normal(0, 0.01, 200)
    model = create_model("ridge", alpha=0.1)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (200,)
    assert np.corrcoef(preds, y)[0, 1] > 0.9


def test_gbm_fit_predict() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.05, 300)
    model = create_model("gbm", n_estimators=50, max_depth=2)
    model.fit(X, y)
    assert model.predict(X).shape == (300,)


# -- features ----------------------------------------------------------------

def test_feature_frame_multiindex() -> None:
    syms, panel, close = _panel(n_days=120, n_symbols=5)
    X = build_feature_frame(panel, ["mom_20", "vol_20", "rsi_14"], syms)
    assert isinstance(X.index, pd.MultiIndex)
    assert X.index.names == ["date", "symbol"]
    assert {"mom_20", "vol_20", "rsi_14"}.issubset(set(X.columns))
    # No infinities after preprocessing.
    assert not np.isinf(X.to_numpy(dtype=float)).any()


def test_feature_builder_requires_close() -> None:
    with pytest.raises(ConfigurationError):
        FeatureBuilder(FeatureConfig(factor_ids=["mom_20"])).build({"open": pd.DataFrame()})


# -- dataset -----------------------------------------------------------------

def test_make_labels_regression() -> None:
    dates = pd.date_range("2023-01-02", periods=5, freq="B")
    close = pd.DataFrame({"A": [10, 11, 12, 13, 14.0]}, index=dates)
    y = make_labels(close, horizon=1, mode="regression")
    # Forward return at t=0 is 11/10-1 = 0.1
    assert np.isclose(y.loc[(dates[0], "A")], 0.1)
    # Last row has no future -> NaN
    assert np.isnan(y.iloc[-1])


def test_make_labels_classification() -> None:
    dates = pd.date_range("2023-01-02", periods=4, freq="B")
    close = pd.DataFrame({"A": [10, 11, 10, 12.0]}, index=dates)
    y = make_labels(close, horizon=1, mode="classification")
    assert y.iloc[0] == 1.0    # up
    assert y.iloc[1] == 0.0    # down
    assert y.iloc[2] == 1.0    # up
    # The final forward return is unknown, not a negative outcome.
    assert np.isnan(y.iloc[-1])


def test_make_labels_bad_horizon() -> None:
    with pytest.raises(ConfigurationError):
        make_labels(pd.DataFrame({"A": [1.0]}), horizon=0)


def test_purged_train_index_excludes_recent() -> None:
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    syms = ["A", "B"]
    idx = pd.MultiIndex.from_product([dates, syms], names=["date", "symbol"])
    train_idx = purged_train_index(
        idx, dates, dates[50],
        train_window_bars=20, horizon_bars=5, purge_bars=5,
    )
    if len(train_idx):
        max_date = train_idx.get_level_values("date").max()
        # Must not include anything after pos - purge - horizon = 50-5-5 = 40
        assert max_date <= dates[40]


def test_purged_train_index_empty_when_insufficient() -> None:
    dates = pd.date_range("2023-01-02", periods=20, freq="B")
    idx = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"])
    train_idx = purged_train_index(
        idx, dates, dates[1],
        train_window_bars=10, horizon_bars=5, purge_bars=5,
    )
    assert len(train_idx) == 0


# -- strategy ----------------------------------------------------------------

def test_ml_strategy_end_to_end() -> None:
    syms, panel, close = _panel(n_days=320, n_symbols=8)
    strat = create_ml_strategy(
        factor_ids=["mom_20", "mom_60", "vol_20", "rsi_14"],
        model_name="ridge",
        horizon=5,
        train_window_bars=200,
        purge_bars=5,
        rebalance_freq="M",
        top_n=4,
        max_weight=0.4,
    )
    targets = strat.generate_targets(syms, panel, close)
    assert set(targets) == set(syms)
    for s in syms:
        assert len(targets[s]) == len(close.index)
        assert all(q >= 0 and q % 100 == 0 for q in targets[s])
    # At least one rebalance should have trained and selected.
    assert any(r.selected or r.scores for r in strat.diagnostics)

    # Attribution is available for the most recent fitted model.
    attribution = strat.explain(method="intrinsic")
    assert attribution is not None
    assert attribution.items
    assert attribution.top(2)


def test_ml_strategy_rejects_unknown_model() -> None:
    with pytest.raises(ConfigurationError):
        create_ml_strategy(factor_ids=["mom_20"], model_name="nope")


def test_ml_strategy_writes_attribution_report() -> None:
    import shutil
    from pathlib import Path

    syms, panel, close = _panel(n_days=320, n_symbols=6)
    root = Path(__file__).resolve().parent / "_ml_report_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    try:
        strat = create_ml_strategy(
            factor_ids=["mom_20", "vol_20"],
            model_name="ridge",
            horizon=5,
            train_window_bars=200,
            purge_bars=5,
            rebalance_freq="M",
            top_n=3,
            max_weight=0.4,
            attribution_report_path=str(root / "attribution.json"),
        )
        strat.generate_targets(syms, panel, close)
        assert (root / "attribution.json").exists()
        assert (root / "attribution.md").exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ml_strategy_writes_reproducible_run_manifest() -> None:
    import shutil
    from pathlib import Path

    from quant.common.reproducibility import load_manifest, panel_fingerprint

    syms, panel, close = _panel(n_days=320, n_symbols=6)
    root = Path(__file__).resolve().parent / "_ml_manifest_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    try:
        manifest_path = root / "manifest.json"
        strat = create_ml_strategy(
            factor_ids=["mom_20", "vol_20"],
            model_name="ridge",
            horizon=5,
            train_window_bars=200,
            purge_bars=5,
            rebalance_freq="M",
            top_n=3,
            max_weight=0.4,
            run_manifest_path=str(manifest_path),
        )
        strat.generate_targets(syms, panel, close)

        assert strat.last_manifest is not None
        assert strat.last_manifest["path"] == str(manifest_path)

        manifest = load_manifest(manifest_path)
        assert manifest.component == "ml_selection"
        assert manifest.model == "ridge"
        assert manifest.inputs["panel"] == panel_fingerprint(panel)
        assert manifest.params["model_name"] == "ridge"
        assert manifest.params["n_rebalances"] > 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ml_strategy_build_config() -> None:
    syms, panel, close = _panel(n_days=250, n_symbols=6)
    strat = create_ml_strategy(
        factor_ids=["mom_20", "vol_20"], model_name="ridge",
        train_window_bars=150, top_n=3, max_weight=0.4,
    )
    cfg = strat.build_strategy_config(syms, panel, close, max_position_pct=0.5)
    assert set(cfg.keys()) >= {"targets", "cash"}
    assert cfg["max_position_pct"] == 0.5


def test_ml_strategy_no_lookahead() -> None:
    """Appending future bars must not change historical targets."""
    syms, panel, close = _panel(n_days=300, n_symbols=6)
    cut = 240
    panel_trunc = {k: v[v.index <= close.index[cut - 1]] for k, v in panel.items()}
    close_trunc = close[close.index <= close.index[cut - 1]]

    strat_a = create_ml_strategy(
        factor_ids=["mom_20", "vol_20"], model_name="ridge",
        train_window_bars=150, purge_bars=5, rebalance_freq="M", top_n=3, max_weight=0.4,
    )
    full = strat_a.generate_targets(syms, panel, close)

    strat_b = create_ml_strategy(
        factor_ids=["mom_20", "vol_20"], model_name="ridge",
        train_window_bars=150, purge_bars=5, rebalance_freq="M", top_n=3, max_weight=0.4,
    )
    trunc = strat_b.generate_targets(syms, panel_trunc, close_trunc)

    for s in syms:
        assert trunc[s] == full[s][:cut], f"look-ahead detected for {s}"
