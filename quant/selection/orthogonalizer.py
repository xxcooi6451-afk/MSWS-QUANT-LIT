"""Factor Orthogonalization Module.

Provides various methods for factor orthogonalization:
  - NoOrthogonalizer: No transformation
  - PCACorrection: Principal Component Analysis
  - GramSchmidtOrthogonalizer: Gram-Schmidt process
  - ICOrthogonalizer: IC-based decorrelation
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class FactorOrthogonalizer(ABC):
    """Abstract base class for factor orthogonalization."""

    @abstractmethod
    def transform(self, factors: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        """Orthogonalize factor values.

        Args:
            factors: {factor_name: {symbol: value}}

        Returns:
            Orthogonalized factors in same format
        """


class NoOrthogonalizer(FactorOrthogonalizer):
    """No orthogonalization - pass through."""

    def transform(self, factors: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return factors


class PCACorrection(FactorOrthogonalizer):
    """PCA-based factor orthogonalization."""

    def __init__(self, n_components: int | None = None, variance_threshold: float = 0.95):
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for PCACorrection. Install with: pip install scikit-learn")
        self.n_components = n_components
        self.variance_threshold = variance_threshold

    def transform(self, factors: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        # Input is {factor: {symbol: value}} -> DataFrame is symbols x factors.
        df = pd.DataFrame(factors)
        df = df.dropna()

        if len(df) < 2 or len(df.columns) < 2:
            return factors

        scaler = StandardScaler()
        scaled = scaler.fit_transform(df.values)

        if self.n_components is None:
            pca = PCA()
            pca.fit(scaled)
            cumsum = np.cumsum(pca.explained_variance_ratio_)
            n = np.searchsorted(cumsum, self.variance_threshold) + 1
        else:
            n = min(self.n_components, len(df.columns))

        pca = PCA(n_components=n)
        components = pca.fit_transform(scaled)

        # Reconstruct orthogonalized factors
        orth_factors = pd.DataFrame(
            components,
            index=df.index,
            columns=[f"PC{i+1}" for i in range(n)]
        )

        # Convert back to dict format
        return {col: orth_factors[col].to_dict() for col in orth_factors.columns}


class GramSchmidtOrthogonalizer(FactorOrthogonalizer):
    """Gram-Schmidt orthogonalization."""

    def transform(self, factors: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        # Input is {factor: {symbol: value}} -> DataFrame is symbols x factors.
        df = pd.DataFrame(factors)
        df = df.dropna()

        if len(df.columns) < 2:
            return factors

        # Gram-Schmidt process
        orth = pd.DataFrame(index=df.index, dtype=float)
        for i, col in enumerate(df.columns):
            v = df[col].values.astype(float)
            for j in range(i):
                u = orth.iloc[:, j].values
                proj = np.dot(v, u) / np.dot(u, u) if np.dot(u, u) > 0 else 0
                v = v - proj * u
            orth[col] = v

        return {col: orth[col].to_dict() for col in orth.columns}


class ICOrthogonalizer(FactorOrthogonalizer):
    """IC-based decorrelation - removes highly correlated factors."""

    def __init__(self, ic_threshold: float = 0.7):
        self.ic_threshold = ic_threshold

    def transform(self, factors: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        # Input is {factor: {symbol: value}} -> DataFrame is symbols x factors.
        df = pd.DataFrame(factors)
        df = df.dropna()

        if len(df.columns) < 2:
            return factors

        # Compute correlation matrix
        corr = df.corr().abs()

        # Find highly correlated pairs and keep only one
        to_remove = set()
        cols = list(df.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if corr.iloc[i, j] > self.ic_threshold:
                    to_remove.add(cols[j])

        kept = [c for c in cols if c not in to_remove]
        return {col: df[col].to_dict() for col in kept}


def create_orthogonalizer(method: str, **kwargs) -> FactorOrthogonalizer:
    """Factory function to create orthogonalizer."""
    orthogonalizers = {
        "none": NoOrthogonalizer,
        "pca": PCACorrection,
        "gram_schmidt": GramSchmidtOrthogonalizer,
        "ic_decorrelate": ICOrthogonalizer,
    }
    if method not in orthogonalizers:
        raise ValueError(f"Unknown orthogonal method: {method}. Available: {list(orthogonalizers.keys())}")
    return orthogonalizers[method](**kwargs)
