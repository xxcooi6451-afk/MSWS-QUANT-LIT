"""Factor tear sheet: cumulative quantiles, long-short NAV and HTML export."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.visualization.charts import generate_factor_tear_sheet


@pytest.fixture()
def tear_sheet_dir():
    root = Path(__file__).resolve().parent / "_tear_sheet_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _panels(
    n_dates: int = 120, n_symbols: int = 8, seed: int = 21
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i:02d}" for i in range(n_symbols)]

    factor = pd.DataFrame(
        rng.normal(size=(n_dates, n_symbols)), index=dates, columns=symbols
    )
    # Give the factor mild predictive power so the long-short leg is non-trivial.
    noise = rng.normal(0, 0.01, (n_dates, n_symbols))
    daily_returns = 0.002 * factor.to_numpy() + noise
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(daily_returns, axis=0)), index=dates, columns=symbols
    )
    return factor, prices


def test_tear_sheet_computes_curves_and_exports_html(tear_sheet_dir):
    factor, prices = _panels()
    result = generate_factor_tear_sheet(
        "mom_20", factor, prices, output_dir=str(tear_sheet_dir)
    )

    charts = result["charts"]
    dates = charts["quantile_cumulative"]["dates"]
    cumulative = charts["quantile_cumulative"]["cumulative"]
    assert dates and cumulative
    assert set(cumulative) == {0, 1, 2, 3, 4}
    for series in cumulative.values():
        assert len(series) == len(dates)
        assert all(np.isfinite(series))

    spread = charts["top_bottom_spread"]
    assert spread["dates"] == dates
    assert len(spread["spread"]) == len(dates)
    assert all(np.isfinite(spread["spread"]))

    ic_values = charts["ic_time_series"]["ic_values"]
    rolling = charts["rolling_ic"]["rolling_ic"]
    assert ic_values and len(rolling) == len(ic_values)
    assert result["metadata"]["n_symbols"] == factor.shape[1]
    assert result["metadata"]["n_dates"] > 0


def test_tear_sheet_writes_self_contained_html(tear_sheet_dir):
    factor, prices = _panels()
    result = generate_factor_tear_sheet(
        "mom/20", factor, prices, output_dir=str(tear_sheet_dir)
    )

    html_path = Path(result["html_path"])
    assert html_path.exists()
    assert html_path.parent == tear_sheet_dir
    assert "mom_20" in html_path.name  # slashes sanitised

    html = html_path.read_text(encoding="utf-8")
    assert "<svg" in html and "</svg>" in html
    assert "多空净值" in html
    assert "摘要指标" in html
    assert "mom/20" in html
    # no external assets: everything is inline
    assert "<script" not in html
    assert result["html"] == html


def test_tear_sheet_without_output_dir_still_returns_html():
    factor, prices = _panels(n_dates=60, n_symbols=6)
    result = generate_factor_tear_sheet("vol_20", factor, prices, output_dir="")
    assert result["html_path"] is None
    assert "<svg" in result["html"]


def test_tear_sheet_handles_degenerate_factor_gracefully(tear_sheet_dir):
    factor, prices = _panels(n_dates=60, n_symbols=6)
    constant = pd.DataFrame(
        1.0, index=factor.index, columns=factor.columns
    )  # qcut cannot split it
    result = generate_factor_tear_sheet(
        "constant", constant, prices, output_dir=str(tear_sheet_dir)
    )
    assert result["charts"]["quantile_cumulative"]["cumulative"] == {}
    assert result["charts"]["top_bottom_spread"]["spread"] == []
    assert result["html_path"] is not None
    assert Path(result["html_path"]).exists()
