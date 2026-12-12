"""Smoke tests for the extended factor library (200+ factors)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import quant.factors.extended_library  # noqa: F401  (side-effect registration)
from quant.factors.basic_library import (
    FACTOR_LIBRARY,
    compute_library_factor,
    list_library_factors,
)


def _make_panel(n_days: int = 300, n_symbols: int = 8, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    symbols = [f"S{i:02d}" for i in range(n_symbols)]

    base = 100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0)
    close = pd.DataFrame(base, index=dates, columns=symbols).abs() + 10

    panel: dict[str, pd.DataFrame] = {}
    panel["close"] = close
    panel["open"] = close * (1 + rng.normal(0, 0.002, close.shape))
    panel["high"] = close * (1 + np.abs(rng.normal(0, 0.005, close.shape)))
    panel["low"] = close * (1 - np.abs(rng.normal(0, 0.005, close.shape)))
    panel["volume"] = pd.DataFrame(
        rng.integers(1_000_000, 10_000_000, close.shape), index=dates, columns=symbols
    )
    panel["amount"] = panel["close"] * panel["volume"]

    # Cross-sectional fundamentals (constant over time is fine for smoke test)
    def wide(col: str, low: float, high: float) -> pd.DataFrame:
        vals = rng.uniform(low, high, (1, n_symbols))
        return pd.DataFrame(np.repeat(vals, n_days, axis=0), index=dates, columns=symbols)

    panel["market_ret"] = pd.DataFrame(
        rng.normal(0, 0.01, (n_days, 1)), index=dates, columns=["MKT"]
    )
    panel["float_shares"] = wide("float_shares", 1e8, 1e9)
    panel["mktcap"] = panel["close"] * panel["float_shares"]
    panel["float_mktcap"] = panel["mktcap"]

    # Financial columns referenced by value/quality/growth factors
    for col in [
        "earnings_ps", "book_ps", "sales_ps", "cash_flow_ps", "dividend_ps",
        "free_cash_flow_ps", "earnings_ttm_ps", "sales_ttm_ps", "book_ps_lf",
        "cash_flow_ttm_ps", "ebit_ps", "fcf_ps", "net_cash_ps", "revenue_ps",
        "roa", "roe", "gross_margin", "operating_margin", "net_margin",
        "asset_turnover", "leverage", "accruals", "roic", "gross_profitability",
        "current_ratio", "quick_ratio", "interest_coverage", "debt_to_equity",
        "roe_ttm", "roa_ttm", "gross_margin_ttm", "net_margin_ttm",
        "total_assets", "total_equity", "net_profit", "revenue",
    ]:
        panel[col] = wide(col, 0.5, 5.0)

    # Alternative / microstructure columns
    panel["northbound_net_buy"] = wide("northbound_net_buy", 1e6, 1e8)
    panel["margin_balance"] = wide("margin_balance", 1e7, 1e9)
    panel["short_interest"] = wide("short_interest", 1e4, 1e7)
    panel["news_sentiment"] = wide("news_sentiment", -1.0, 1.0)
    panel["analyst_revision"] = wide("analyst_revision", -0.1, 0.1)
    return panel


def test_factor_count_exceeds_200() -> None:
    factors = list_library_factors()
    assert len(factors) >= 200, f"expected >=200 factors, got {len(factors)}"


def test_all_factors_compute_without_error() -> None:
    panel = _make_panel()
    failures: dict[str, str] = {}
    empty: list[str] = []

    for fid in list_library_factors():
        try:
            frame = compute_library_factor(fid, panel)
            if frame is None or frame.empty:
                empty.append(fid)
        except Exception as exc:  # noqa: BLE001
            failures[fid] = f"{type(exc).__name__}: {exc}"

    assert not failures, f"factors failed to compute: {failures}"
    assert not empty, f"factors produced empty output: {empty}"


def test_factor_library_metadata_consistency() -> None:
    for fid, spec in FACTOR_LIBRARY.items():
        assert spec.id == fid, f"spec.id mismatch for {fid}"
        assert spec.kind, f"missing kind for {fid}"
        assert callable(spec.load), f"load not callable for {fid}"
