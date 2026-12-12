"""GP v2.0 Deflated Sharpe Ratio

Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio
for evaluating factor performance under multiple testing
"""

import math
from dataclasses import dataclass

from scipy import stats


@dataclass
class DeflatedSharpeConfig:
    alpha: float = 0.05
    n_trials: int = 1
    return_distribution: str = "normal"
    df: int | None = None


def expected_maximum_sharpe(n_trials: int, mean: float = 0.0, std: float = 1.0, distribution: str = "normal") -> float:
    if n_trials <= 1:
        return mean
    gamma = 0.5772156649
    expected_max_z = math.sqrt(2 * math.log(n_trials)) - (gamma + math.log(math.log(n_trials))) / (2 * math.sqrt(2 * math.log(n_trials)))
    return mean + std * expected_max_z


def deflated_sharpe_ratio(
    sr: float,
    n_trials: int,
    mean: float = 0.0,
    std: float = 1.0,
    distribution: str = "normal",
    df: int | None = None
) -> float:
    if n_trials <= 1:
        return (sr - mean) / (std + 1e-8)
    expected_max = expected_maximum_sharpe(n_trials, mean, std, "normal")
    return (sr - expected_max) / (std + 1e-8)


def probabilistic_sharpe_ratio(
    sr: float,
    sr_benchmark: float = 0.0,
    n_obs: int = 100,
    skew: float = 0.0,
    kurtosis: float = 3.0
) -> float:
    if n_obs <= 1:
        return 0.5
    var_adj = 1.0 + 0.5 * sr**2 - skew * sr + (kurtosis - 3) / 4 * sr**2
    if var_adj <= 0:
        var_adj = 1e-8
    z_score = (sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(var_adj)
    return float(stats.norm.cdf(z_score))


def deflated_probabilistic_sharpe_ratio(
    sr: float,
    n_trials: int,
    n_obs: int = 100,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    sr_benchmark: float = 0.0
) -> float:
    psr = probabilistic_sharpe_ratio(sr, 0.0, n_obs, 0.0, 3.0)
    deflated_sr = (sr - expected_maximum_sharpe(n_trials)) / 1.0
    return float(psr * max(0, deflated_sr / (sr + 1e-8)))


@dataclass
class DeflatedSharpeResult:
    sr: float
    deflated_sr: float
    psr: float
    dpsr: float
    expected_max_sr: float
    n_trials: int
    psr_benchmark: float
    details: dict = None

    def to_dict(self) -> dict:
        return {
            "sr": self.sr,
            "deflated_sr": self.deflated_sr,
            "psr": self.psr,
            "dpsr": self.dpsr,
            "expected_max_sr": self.expected_max_sr,
            "n_trials": self.n_trials,
            "psr_benchmark": self.psr_benchmark,
            "details": self.details or {},
        }


class DeflatedSharpeCalculator:
    def __init__(self, config=None):
        self.config = config

    def calculate(self, sr: float, n_trials: int, **kwargs) -> DeflatedSharpeResult:
        expected_maximum_sharpe(n_trials)
        deflated = (sr - expected_maximum_sharpe(n_trials)) / 1.0
        psr = probabilistic_sharpe_ratio(sr)
        dpsr = deflated_probabilistic_sharpe_ratio(sr, kwargs.get("n_trials", 1))
        return DeflatedSharpeResult(
            sr=sr,
            deflated_sr=deflated,
            psr=psr,
            dpsr=dpsr,
            expected_max_sr=expected_maximum_sharpe(n_trials),
            n_trials=n_trials,
            psr_benchmark=0.0,
            details={},
        )


def calculate_deflated_sharpe(
    sr: float,
    n_trials: int,
    n_obs: int = 100,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    **kwargs
) -> DeflatedSharpeResult:
    calculator = DeflatedSharpeCalculator()
    return calculator.calculate(sr, n_trials, **kwargs)


__all__ = [
    "expected_maximum_sharpe",
    "deflated_sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "deflated_probabilistic_sharpe_ratio",
    "DeflatedSharpeResult",
    "DeflatedSharpeCalculator",
    "calculate_deflated_sharpe",
]
