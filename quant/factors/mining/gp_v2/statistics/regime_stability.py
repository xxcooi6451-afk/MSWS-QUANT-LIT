"""GP v2.0 Regime-Aware Stability"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

try:
    from hmmlearn import hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    hmm = None

import warnings

warnings.filterwarnings("ignore")


@dataclass
class RegimeConfig:
    n_regimes: int = 2
    method: str = "hmm"
    lookback: int = 60
    min_regime_length: int = 10
    feature_columns: list[str] = field(default_factory=lambda: ["returns", "volatility"])


@dataclass
class RegimeStabilityResult:
    factor_name: str
    n_regimes: int
    regime_labels: np.ndarray
    regime_icir: dict[int, float]
    regime_stability: dict[int, float]
    overall_stability: float
    regime_transition_matrix: np.ndarray
    regime_durations: dict[int, float]
    regime_weights: dict[int, float]
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "n_regimes": self.n_regimes,
            "regime_labels": self.regime_labels.tolist(),
            "regime_icir": {str(k): v for k, v in self.regime_icir.items()},
            "regime_stability": {str(k): v for k, v in self.regime_stability.items()},
            "overall_stability": self.overall_stability,
            "regime_transition_matrix": self.regime_transition_matrix.tolist(),
            "regime_durations": {str(k): v for k, v in self.regime_durations.items()},
            "regime_weights": {str(k): v for k, v in self.regime_weights.items()},
            "details": self.details or {},
        }


class RegimeDetector:
    def __init__(self, config: RegimeConfig):
        self.config = config

    def detect_regimes(self, returns: npt.NDArray[np.float64], features: npt.NDArray[np.float64] | None = None) -> npt.NDArray[np.int64]:
        del features  #  regime labels are derived from returns,保留旧签名。
        if self.config.method == "hmm":
            return self._hmm_regimes(returns)
        if self.config.method == "gmm":
            return self._gmm_regimes(returns)
        if self.config.method == "threshold":
            return self._threshold_regimes(returns)
        raise ValueError(f"Unknown method: {self.config.method}")

    def _hmm_regimes(self, returns: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        n = len(returns)
        if n < self.config.lookback:
            return np.zeros(n, dtype=np.int64)

        features = []
        for i in range(self.config.lookback, n):
            window = returns[i-self.config.lookback:i]
            feat = [np.mean(window), np.std(window), stats.skew(window), stats.kurtosis(window)]
            features.append(feat)

        if len(features) < 10:
            return np.zeros(n, dtype=np.int64)

        features = np.array(features)

        try:
            from hmmlearn import hmm
            model = hmm.GaussianHMM(
                n_components=self.config.n_regimes,
                covariance_type="full",
                n_iter=100,
                random_state=42
            )
            model.fit(features)
            hidden_states = model.predict(features)

            labels: npt.NDArray[np.int64] = np.zeros(n, dtype=np.int64)
            labels[self.config.lookback:] = hidden_states
        except Exception:
            return np.zeros(n, dtype=np.int64)
        else:
            return labels

    def _gmm_regimes(self, returns: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        n = len(returns)
        features = []
        for i in range(self.config.lookback, n):
            window = returns[i-self.config.lookback:i]
            feat = [np.mean(window), np.std(window)]
            features.append(feat)

        if len(features) < 10:
            return np.zeros(n, dtype=np.int64)

        features = np.array(features)

        try:
            gmm = GaussianMixture(
                n_components=self.config.n_regimes,
                covariance_type="full",
                random_state=42
            )
            gmm.fit(features)
            labels = gmm.predict(features)

            labels_full: npt.NDArray[np.int64] = np.zeros(n, dtype=np.int64)
            labels_full[self.config.lookback:] = labels
        except Exception:
            return np.zeros(n, dtype=np.int64)
        else:
            return labels_full

    def _threshold_regimes(self, returns: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        rolling_vol = pd.Series(returns).rolling(self.config.lookback).std()
        vol_median = rolling_vol.median()

        labels: npt.NDArray[np.int64] = np.zeros(len(returns), dtype=np.int64)
        labels[rolling_vol > vol_median] = 1
        return labels


class RegimeStabilityAnalyzer:
    def __init__(self, config: RegimeConfig):
        self.config = config
        self.detector = RegimeDetector(config)

    def analyze(
        self,
        factor_values: npt.NDArray[np.float64],
        returns: npt.NDArray[np.float64],
        factor_name: str = "factor"
    ) -> RegimeStabilityResult:
        n = len(factor_values)
        if n < 20:
            return RegimeStabilityResult(
                factor_name=factor_name,
                n_regimes=1,
                regime_labels=np.zeros(n, dtype=int),
                regime_icir={0: 0.0},
                regime_stability={0: 0.0},
                overall_stability=0.0,
                regime_transition_matrix=np.array([[1.0]]),
                regime_durations={0: float(n)},
                regime_weights={0: 1.0},
            )

        regime_labels = self.detector.detect_regimes(returns)
        # Align regime_labels with factor_values and returns
        if len(regime_labels) < len(factor_values):
            # Pad with first regime
            regime_labels = np.pad(regime_labels, (len(factor_values) - len(regime_labels), 0), mode="constant", constant_values=regime_labels[0])
        len(np.unique(regime_labels))

        regime_icir: dict[int, float] = {}
        regime_stability: dict[int, float] = {}

        for regime in range(self.config.n_regimes):
            mask = regime_labels == regime
            if np.sum(mask) < 20:
                regime_icir[regime] = 0.0
                regime_stability[regime] = 0.0
                continue

            fv = factor_values[mask]
            ret = returns[mask]

            ic, _ = stats.spearmanr(fv, ret)
            icir = ic * np.sqrt(len(fv)) if not np.isnan(ic) else 0.0
            regime_icir[regime] = icir

            window = min(20, len(fv) // 2)
            if window >= 10:
                rolling_ics = []
                for i in range(window, len(fv)):
                    fv_win = fv[i-window:i]
                    ret_win = ret[i-window:i]
                    ic, _ = stats.spearmanr(fv_win, ret_win)
                    if not np.isnan(ic):
                        rolling_ics.append(ic)

                if len(rolling_ics) >= 5:
                    stability = float(np.mean(rolling_ics) / (np.std(rolling_ics) + 1e-8))
                else:
                    stability = 0.0
            else:
                stability = 0.0

        regime_stability[regime] = stability

        trans_matrix = self._compute_transition_matrix(regime_labels)
        durations = self._compute_durations(regime_labels)
        weights = {r: np.mean(regime_labels == r) for r in range(self.config.n_regimes)}

        overall = sum(
            weights.get(r, 0) * stability
            for r, stability in regime_stability.items()
        )

        return RegimeStabilityResult(
            factor_name=factor_name,
            n_regimes=self.config.n_regimes,
            regime_labels=regime_labels,
            regime_icir=regime_icir,
            regime_stability=regime_stability,
            overall_stability=overall,
            regime_transition_matrix=self._compute_transition_matrix(regime_labels),
            regime_durations=self._compute_durations(regime_labels),
            regime_weights={r: np.mean(regime_labels == r) for r in range(self.config.n_regimes)},
        )

    def _compute_transition_matrix(self, labels: np.ndarray) -> npt.NDArray[np.float64]:
        n_regimes = len(np.unique(labels))
        trans = np.zeros((n_regimes, n_regimes))
        for i in range(1, len(labels)):
            trans[labels[i-1], labels[i]] += 1
        row_sums = trans.sum(axis=1, keepdims=True)
        return np.divide(trans, row_sums, where=row_sums!=0)

    def _compute_durations(self, labels: npt.NDArray[np.int64]) -> dict[int, float]:
        durations: dict[int, float] = {}
        current_label = int(labels[0])
        count = 1
        for label in labels[1:]:
            label_int = int(label)
            if label_int == current_label:
                count += 1
            else:
                if current_label not in durations:
                    durations[current_label] = 0
                durations[current_label] = max(durations[current_label], count)
                current_label = label_int
                count = 1
        if current_label not in durations:
            durations[current_label] = 0
        durations[current_label] = max(durations[current_label], count)
        return durations


def analyze_regime_stability(
    factor_values: npt.NDArray[np.float64],
    returns: npt.NDArray[np.float64],
    n_regimes: int = 2,
    method: str = "hmm",
    **kwargs: Any
) -> RegimeStabilityResult:
    del kwargs  # 配置由 n_regimes 和 method 显式给出，保留旧签名。
    config = RegimeConfig(n_regimes=n_regimes, method=method)
    analyzer = RegimeStabilityAnalyzer(config)
    return analyzer.analyze(factor_values, returns)


__all__ = [
    "RegimeConfig",
    "RegimeStabilityResult",
    "RegimeDetector",
    "RegimeStabilityAnalyzer",
    "analyze_regime_stability",
]
