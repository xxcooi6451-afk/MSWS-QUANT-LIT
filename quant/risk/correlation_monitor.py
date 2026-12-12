"""Correlation Monitoring Module.

Real-time and historical correlation monitoring:
  - Rolling correlation matrices
  - Correlation regime detection
  - Tail correlation / tail dependence
  - Correlation clustering (hierarchical)
  - Correlation shock detection
  - Correlation risk budgeting
  - Minimum spanning tree (MST) for portfolio structure
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.covariance import GraphicalLassoCV, LedoitWolf


class CorrelationMethod(StrEnum):
    """Correlation estimation methods."""
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"
    SHRINKAGE = "shrinkage"          # Ledoit-Wolf
    GRAPHICAL_LASSO = "graphical_lasso"  # Sparse precision matrix
    EWMA = "ewma"                    # Exponentially weighted
    DCC = "dcc"                      # Dynamic Conditional Correlation


@dataclass
class CorrelationMatrix:
    """Container for correlation matrix with metadata."""
    matrix: pd.DataFrame
    method: CorrelationMethod
    window: int | None
    timestamp: pd.Timestamp
    assets: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_numpy(self) -> np.ndarray:
        return self.matrix.values

    def get_pair(self, asset1: str, asset2: str) -> float:
        return self.matrix.loc[asset1, asset2]

    def get_row(self, asset: str) -> pd.Series:
        return self.matrix.loc[asset]


def _upper_triangle(matrix: pd.DataFrame) -> list[float]:
    return [
        matrix.iloc[i, j]
        for i in range(len(matrix.columns))
        for j in range(i + 1, len(matrix.columns))
    ]


@dataclass
class CorrelationAlert:
    """Alert for correlation anomalies."""
    alert_type: str                   # "shock", "regime_change", "breakdown"
    severity: str                     # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    message: str
    assets_involved: list[str]
    current_value: float
    threshold: float
    timestamp: pd.Timestamp
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegimeResult:
    """Correlation regime detection result."""
    n_regimes: int
    regime_labels: np.ndarray
    regime_correlations: list[np.ndarray]
    regime_probabilities: np.ndarray
    transition_matrix: np.ndarray
    current_regime: int
    regime_names: list[str] = field(default_factory=list)


class CorrelationMonitor:
    """Real-time and historical correlation monitoring."""

    def __init__(
        self,
        returns: pd.DataFrame,
        method: CorrelationMethod = CorrelationMethod.PEARSON,
        window: int = 60,
        ewma_lambda: float = 0.94,
    ):
        """
        Args:
            returns: Asset returns (date x asset)
            method: Correlation estimation method
            window: Rolling window size
            ewma_lambda: EWMA decay factor (RiskMetrics default 0.94)
        """
        self.returns = returns
        self.method = method
        self.window = window
        self.ewma_lambda = ewma_lambda

        self._correlation_history: list[CorrelationMatrix] = []
        self._alerts: list[CorrelationAlert] = []
        self._regime_model = None

    def compute_correlation(
        self,
        returns: pd.DataFrame | None = None,
        method: CorrelationMethod | None = None,
        window: int | None = None,
    ) -> CorrelationMatrix:
        """Compute correlation matrix."""
        returns = returns if returns is not None else self.returns
        method = method if method is not None else self.method
        window = window if window is not None else self.window

        # Use rolling window
        if window and len(returns) > window:
            returns = returns.tail(window)

        if method == CorrelationMethod.PEARSON:
            corr = returns.corr(method="pearson")
        elif method == CorrelationMethod.SPEARMAN:
            corr = returns.corr(method="spearman")
        elif method == CorrelationMethod.KENDALL:
            corr = returns.corr(method="kendall")
        elif method == CorrelationMethod.SHRINKAGE:
            corr = self._shrinkage_correlation(returns)
        elif method == CorrelationMethod.GRAPHICAL_LASSO:
            corr = self._graphical_lasso_correlation(returns)
        elif method == CorrelationMethod.EWMA:
            corr = self._ewma_correlation(returns)
        elif method == CorrelationMethod.DCC:
            corr = self._dcc_correlation(returns)
        else:
            corr = returns.corr(method="pearson")

        matrix = CorrelationMatrix(
            matrix=corr,
            method=method,
            window=window,
            timestamp=returns.index[-1],
            assets=corr.columns.tolist(),
            metadata={"n_obs": len(returns)},
        )

        self._correlation_history.append(matrix)
        return matrix

    def _shrinkage_correlation(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Ledoit-Wolf shrinkage estimator."""
        lw = LedoitWolf()
        lw.fit(returns.dropna())
        cov = lw.covariance_
        # Convert to correlation
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)

    def _graphical_lasso_correlation(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Sparse precision matrix estimation."""
        gl = GraphicalLassoCV(cv=3)
        gl.fit(returns.dropna())
        precision = gl.precision_
        # Convert precision to correlation
        std = np.sqrt(np.diag(np.linalg.inv(precision)))
        corr = np.linalg.inv(precision) / np.outer(std, std)
        return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)

    def _ewma_correlation(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Exponentially Weighted Moving Average correlation."""
        # RiskMetrics methodology
        n = len(returns)
        assets = returns.columns
        cov = np.zeros((len(assets), len(assets)))

        for i in range(n):
            w = self.ewma_lambda ** (n - 1 - i)
            r = returns.iloc[i].values
            r = r[~np.isnan(r)]
            if len(r) > 0:
                cov += w * np.outer(r, r)

        # Normalize weights
        total_weight = sum(self.ewma_lambda ** i for i in range(n))
        cov /= total_weight

        # Convert to correlation
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr[np.isnan(corr)] = 0
        np.fill_diagonal(corr, 1.0)

        return pd.DataFrame(corr, index=assets, columns=assets)

    def _dcc_correlation(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Dynamic Conditional Correlation (simplified)."""
        # Simplified DCC: use rolling correlation with GARCH-style dynamics
        # Full DCC requires GARCH estimation - use EWMA as approximation
        return self._ewma_correlation(returns)

    def compute_rolling_correlations(
        self,
        asset_pairs: list[tuple[str, str]] | None = None,
        window: int | None = None,
    ) -> pd.DataFrame:
        """Compute rolling correlations for specified pairs."""
        window = window if window is not None else self.window
        returns = self.returns

        if asset_pairs is None:
            assets = returns.columns.tolist()
            asset_pairs = [(assets[i], assets[j]) for i in range(len(assets)) for j in range(i+1, len(assets))]

        rolling_corrs = {}
        for a1, a2 in asset_pairs:
            if a1 in returns.columns and a2 in returns.columns:
                r1 = returns[a1]
                r2 = returns[a2]
                rolling_corrs[f"{a1}_{a2}"] = r1.rolling(window).corr(r2)

        return pd.DataFrame(rolling_corrs, index=returns.index)

    def detect_correlation_shocks(
        self,
        threshold: float = 0.3,
        min_duration: int = 5,
    ) -> list[CorrelationAlert]:
        """Detect sudden correlation changes (shocks)."""
        del min_duration
        alerts = []

        # Need at least 2 correlation matrices
        if len(self._correlation_history) < 2:
            return alerts

        curr = self._correlation_history[-1].matrix
        prev = self._correlation_history[-2].matrix

        # Compute correlation changes
        diff = curr - prev

        # Find large changes
        for i in range(len(curr.columns)):
            for j in range(i+1, len(curr.columns)):
                change = abs(diff.iloc[i, j])
                if change > threshold:
                    asset1 = curr.columns[i]
                    asset2 = curr.columns[j]
                    alerts.append(CorrelationAlert(
                        alert_type="shock",
                        severity="HIGH" if change > threshold * 2 else "MEDIUM",
                        message=f"Correlation shock: {asset1}-{asset2} changed by {change:.3f}",
                        assets_involved=[asset1, asset2],
                        current_value=curr.iloc[i, j],
                        threshold=threshold,
                        timestamp=curr.index[-1] if hasattr(curr, 'index') else pd.Timestamp.now(),
                        details={
                            "previous": prev.iloc[i, j],
                            "current": curr.iloc[i, j],
                            "change": diff.iloc[i, j],
                        }
                    ))

        return alerts

    def detect_regime_changes(
        self,
        n_regimes: int = 3,
        lookback: int = 250,
    ) -> RegimeResult:
        """Detect correlation regimes using HMM/GMM on correlation space."""
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        # Use rolling correlations as features
        if len(self._correlation_history) < lookback:
            lookback = len(self._correlation_history)

        # Extract upper triangle of correlation matrices as features
        features, timestamps = [], []

        for cm in self._correlation_history[-lookback:]:
            corr = cm.matrix
            features.append(_upper_triangle(corr))
            timestamps.append(cm.timestamp)

        if len(features) < n_regimes * 10:
            # Not enough data
            return RegimeResult(
                n_regimes=1,
                regime_labels=np.zeros(len(features), dtype=int),
                regime_correlations=[features[-1]] if features else [],
                regime_probabilities=np.ones((len(features), 1)),
                transition_matrix=np.array([[1.0]]),
                current_regime=0,
                regime_names=["normal"],
            )

        X = np.array(features)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Fit GMM
        gmm = GaussianMixture(n_components=n_regimes, random_state=42)
        gmm.fit(X_scaled)

        labels = gmm.predict(X_scaled)
        probs = gmm.predict_proba(X_scaled)

        # Compute regime correlation matrices
        regime_corrs = []
        regime_names = []
        for r in range(n_regimes):
            mask = labels == r
            if mask.any():
                avg_corr = X[mask].mean(axis=0)
                # Reconstruct matrix
                n_assets = len(self._correlation_history[-1].matrix.columns)
                mat = np.eye(n_assets)
                idx = 0
                for j in range(n_assets):
                    for k in range(j+1, n_assets):
                        mat[j, k] = avg_corr[idx]
                        mat[k, j] = avg_corr[idx]
                        idx += 1
                regime_corrs.append(mat)
                regime_names.append(f"regime_{r}")

        # Transition matrix
        trans = np.zeros((n_regimes, n_regimes))
        for i in range(1, len(labels)):
            trans[labels[i-1], labels[i]] += 1
        trans = trans / trans.sum(axis=1, keepdims=True)
        trans[np.isnan(trans)] = 0
        np.fill_diagonal(trans, 1 - trans.sum(axis=1) + np.diag(trans))

        return RegimeResult(
            n_regimes=n_regimes,
            regime_labels=labels,
            regime_correlations=regime_corrs,
            regime_probabilities=probs,
            transition_matrix=trans,
            current_regime=labels[-1],
            regime_names=regime_names,
        )

    def compute_tail_correlation(
        self,
        returns: pd.DataFrame | None = None,
        threshold: float = 0.05,
    ) -> pd.DataFrame:
        """Compute tail dependence / tail correlation."""
        returns = returns if returns is not None else self.returns
        assets = returns.columns
        n = len(assets)

        tail_corr = np.zeros((n, n))

        for i in range(n):
            for j in range(i+1, n):
                r1 = returns.iloc[:, i]
                r2 = returns.iloc[:, j]

                # Lower tail (both negative extreme)
                q1_low = r1.quantile(threshold)
                q2_low = r2.quantile(threshold)
                joint_low = ((r1 <= q1_low) & (r2 <= q2_low)).sum()
                marg_low = (r1 <= q1_low).sum()

                tau_low = joint_low / marg_low if marg_low > 0 else 0

                # Upper tail (both positive extreme)
                q1_up = r1.quantile(1 - threshold)
                q2_up = r2.quantile(1 - threshold)
                joint_up = ((r1 >= q1_up) & (r2 >= q2_up)).sum()
                marg_up = (r1 >= q1_up).sum()

                tau_up = joint_up / marg_up if marg_up > 0 else 0

                # Average tail dependence
                tail_dep = (tau_low + tau_up) / 2
                tail_corr[i, j] = tail_dep
                tail_corr[j, i] = tail_dep

        np.fill_diagonal(tail_corr, 1.0)

        return pd.DataFrame(tail_corr, index=assets, columns=assets)

    def compute_minimum_spanning_tree(self) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
        """Compute MST from correlation distance matrix."""
        corr = self.compute_correlation().matrix
        assets = corr.columns.tolist()
        n = len(assets)

        dist = np.sqrt(2 * (1 - corr.values))
        np.fill_diagonal(dist, np.inf)

        # Use Prim's algorithm or networkx
        try:
            import networkx as nx
            G = nx.Graph()
            for i in range(n):
                G.add_node(assets[i])
            for i in range(n):
                for j in range(i+1, n):
                    G.add_edge(assets[i], assets[j], weight=dist[i, j])
            mst = nx.minimum_spanning_tree(G)
            edges = [(u, v, d['weight']) for u, v, d in mst.edges(data=True)]
        except ImportError:
            # Prim's algorithm implementation
            edges = self._prim_mst(dist, assets)

        # Create MST distance matrix
        mst_dist = np.zeros((n, n))
        for u, v, w in edges:
            i = assets.index(u)
            j = assets.index(v)
            mst_dist[i, j] = w
            mst_dist[j, i] = w

        mst_df = pd.DataFrame(mst_dist, index=assets, columns=assets)
        return mst_df, edges

    def _prim_mst(self, dist: np.ndarray, assets: list[str]) -> list[tuple[str, str, float]]:
        """Prim's algorithm for MST."""
        n = len(assets)
        visited = [False] * n
        visited[0] = True
        edges = []

        for _ in range(n - 1):
            min_edge = None
            min_weight = np.inf

            for i in range(n):
                if visited[i]:
                    for j in range(n):
                        if not visited[j] and dist[i, j] < min_weight:
                            min_weight = dist[i, j]
                            min_edge = (i, j)

            if min_edge:
                i, j = min_edge
                visited[j] = True
                edges.append((assets[i], assets[j], min_weight))

        return edges

    def correlation_clustering(
        self,
        n_clusters: int = None,
        method: str = "ward",
    ) -> dict[str, Any]:
        """Hierarchical clustering of assets by correlation."""
        corr = self.compute_correlation().matrix
        assets = corr.columns.tolist()
        n = len(assets)

        # Distance matrix
        dist = np.sqrt(2 * (1 - corr.values))
        np.fill_diagonal(dist, 0)

        # Hierarchical clustering
        linkage = hierarchy.linkage(squareform(dist), method=method)

        if n_clusters is None:
            # Auto-detect using dendrogram
            n_clusters = min(max(3, n // 5), 10)

        clusters = hierarchy.fcluster(linkage, n_clusters, criterion='maxclust')

        # Build cluster info
        cluster_info = {}
        for i, asset in enumerate(assets):
            c = clusters[i]
            if c not in cluster_info:
                cluster_info[c] = []
            cluster_info[c].append(asset)

        return {
            "linkage": linkage,
            "clusters": clusters,
            "cluster_assets": cluster_info,
            "n_clusters": n_clusters,
            "distance_matrix": dist,
            "assets": assets,
        }

    def correlation_risk_budget(
        self,
        weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute correlation risk contributions (like risk budgeting)."""
        if weights is None:
            weights = {a: 1.0/len(self.returns.columns) for a in self.returns.columns}

        w = np.array([weights.get(a, 0) for a in self.returns.columns])
        corr = self.compute_correlation().matrix.values

        # Portfolio variance
        port_var = w @ corr @ w

        # Euler decomposition of variance: RC_i = w_i * (Sigma w)_i, so that
        # sum_i RC_i == w' Sigma w == port_var.
        mrc = corr @ w
        rc = w * mrc  # Risk contributions

        # Normalize
        rc_pct = rc / port_var if port_var > 0 else rc

        return {a: float(rc_pct[i]) for i, a in enumerate(self.returns.columns)}

    def detect_correlation_breakdown(
        self,
        min_corr: float = 0.3,
        persistence: int = 10,
    ) -> list[CorrelationAlert]:
        """Detect when correlations break down (diversification failure)."""
        alerts = []

        if len(self._correlation_history) < persistence:
            return alerts

        recent = self._correlation_history[-persistence:]

        # Check if average correlation exceeds threshold
        avg_corrs = []
        for cm in recent:
            upper = _upper_triangle(cm.matrix)
            avg_corrs.append(np.mean(upper))

        avg_corrs = np.array(avg_corrs)

        # Check for sustained high correlation
        if np.all(avg_corrs > min_corr):
            alerts.append(CorrelationAlert(
                alert_type="breakdown",
                severity="HIGH",
                message=f"Correlation breakdown: average correlation > {min_corr} for {persistence} periods",
                assets_involved=list(self.returns.columns),
                current_value=avg_corrs[-1],
                threshold=min_corr,
                timestamp=recent[-1].timestamp,
                details={
                    "avg_correlations": avg_corrs.tolist(),
                    "persistence": persistence,
                }
            ))

        return alerts

    def get_correlation_dashboard(self) -> dict[str, Any]:
        """Get comprehensive correlation dashboard data."""
        current = self.compute_correlation()

        # Rolling correlations for key pairs
        assets = self.returns.columns.tolist()
        pairs = [(assets[i], assets[j]) for i in range(min(5, len(assets))) for j in range(i+1, min(5, len(assets)))]
        rolling = self.compute_rolling_correlations(pairs)

        # Eigenvalue analysis
        eigvals, eigvecs = np.linalg.eigh(current.matrix.values)
        eigvals = eigvals[::-1]
        explained_var = eigvals / eigvals.sum()

        return {
            "current_correlation": current.matrix.to_dict(),
            "timestamp": current.timestamp,
            "method": current.method.value,
            "window": current.window,
            "rolling_correlations": rolling.to_dict() if not rolling.empty else {},
            "eigenvalues": eigvals.tolist(),
            "explained_variance": explained_var.tolist(),
            "condition_number": float(eigvals[0] / eigvals[-1]) if eigvals[-1] > 0 else np.inf,
            "avg_correlation": float(np.mean([current.matrix.iloc[i, j] for i in range(len(assets)) for j in range(i+1, len(assets))])),
            "max_correlation": float(np.max([current.matrix.iloc[i, j] for i in range(len(assets)) for j in range(i+1, len(assets))])),
            "min_correlation": float(np.min([current.matrix.iloc[i, j] for i in range(len(assets)) for j in range(i+1, len(assets))])),
            "alerts": [vars(a) for a in self._alerts[-10:]],  # Last 10 alerts
        }
