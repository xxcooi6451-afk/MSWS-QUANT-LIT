"""Feature engineering for ML strategies.

Builds a long-format feature matrix from the shared factor panel. Each row is a
``(date, symbol)`` observation; each column is a factor value. Because every
library factor is computed with backward-looking rolling windows, a row at date
``d`` never contains information from after ``d`` (PIT-safe by construction).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.factors.basic_library import compute_library_factor, list_library_factors


def _to_long(wide: pd.DataFrame, name: str) -> pd.Series:
    """Flatten a wide (date x symbol) table into a MultiIndex Series, keeping NaN."""
    values = wide.to_numpy(dtype=float).ravel()
    mi = pd.MultiIndex.from_product(
        [wide.index, wide.columns], names=["date", "symbol"]
    )
    return pd.Series(values, index=mi, name=name)


@dataclass
class FeatureConfig:
    """Configuration for :class:`FeatureBuilder`."""

    factor_ids: list[str] = field(default_factory=list)
    winsorize: bool = True
    winsorize_n: float = 5.0
    standardize: bool = True
    fillna: str = "cross_section_median"   # "cross_section_median" | "zero" | "none"


class FeatureBuilder:
    """Turn the factor panel into a long-format ML feature matrix."""

    def __init__(self, config: FeatureConfig):
        self.config = config
        self.factor_ids = config.factor_ids or list_library_factors()

    # -- per-series preprocessing (applied to one factor across symbols) -----

    @staticmethod
    def _winsorize_series(s: pd.Series, n: float) -> pd.Series:
        vals = s.dropna()
        if vals.empty:
            return s
        med = vals.median()
        mad = (vals - med).abs().median()
        if mad <= 0:
            return s
        k = n * 1.4826 * mad
        return s.clip(med - k, med + k)

    @staticmethod
    def _zscore_series(s: pd.Series) -> pd.Series:
        vals = s.dropna()
        if len(vals) < 2:
            return s
        sd = vals.std()
        if sd <= 0 or np.isnan(sd):
            return s * 0.0
        return (s - vals.mean()) / sd

    def _prepare_block(self, block: pd.DataFrame) -> pd.DataFrame:
        if self.config.winsorize:
            block = block.apply(
                lambda col: self._winsorize_series(col, self.config.winsorize_n)
            )
        if self.config.standardize:
            block = block.apply(self._zscore_series)
        if self.config.fillna == "cross_section_median":
            block = block.apply(lambda col: col.fillna(col.median()))
        elif self.config.fillna == "zero":
            block = block.fillna(0.0)
        return block

    # -- main build ----------------------------------------------------------

    def build(
        self,
        panel: dict[str, pd.DataFrame],
        universe: list[str] | None = None,
        *,
        as_of: str | None = None,
    ) -> pd.DataFrame:
        """Return a MultiIndex ``(date, symbol)`` feature frame."""
        if "close" not in panel:
            raise ConfigurationError("panel must contain 'close'")
        close = panel["close"]
        syms = universe if universe is not None else list(close.columns)
        syms = [s for s in syms if s in close.columns]
        if not syms:
            raise ConfigurationError("no symbols available in panel")

        idx = close.index
        if as_of is not None:
            idx = idx[idx <= pd.Timestamp(as_of)]

        series_list: list[pd.Series] = []
        for fid in self.factor_ids:
            try:
                wide = compute_library_factor(fid, panel)
            except Exception:
                continue
            wide = wide.reindex(index=idx, columns=syms)
            series_list.append(_to_long(wide, fid))

        if not series_list:
            raise ConfigurationError("no factors could be computed for the panel")

        X = pd.concat(series_list, axis=1)
        X.index.names = ["date", "symbol"]

        # Cross-sectional preprocessing per date.
        parts: list[pd.DataFrame] = []
        for date, block in X.groupby(level="date", sort=True):
            block = block.droplevel("date")
            if self.config.winsorize or self.config.standardize \
                    or self.config.fillna != "none":
                block = self._prepare_block(block)
            block.index = pd.MultiIndex.from_product(
                [[date], block.index], names=["date", "symbol"]
            )
            parts.append(block)
        return pd.concat(parts) if parts else X



def build_feature_frame(
    panel: dict[str, pd.DataFrame],
    factor_ids: list[str],
    universe: list[str] | None = None,
    *,
    standardize: bool = True,
    winsorize: bool = True,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Convenience wrapper around :class:`FeatureBuilder`."""
    builder = FeatureBuilder(FeatureConfig(
        factor_ids=factor_ids, standardize=standardize, winsorize=winsorize,
    ))
    return builder.build(panel, universe, as_of=as_of)


__all__ = ["FeatureConfig", "FeatureBuilder", "build_feature_frame", "_to_long"]
