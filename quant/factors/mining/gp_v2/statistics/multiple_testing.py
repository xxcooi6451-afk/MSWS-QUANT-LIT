"""GP v2.0 Multiple Testing Correction

Bonferroni, Holm, Benjamini-Hochberg FDR, Benjamini-Yekutieli
"""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy import stats


class CorrectionMethod(Enum):
    NONE = "none"
    BONFERRONI = "bonferroni"
    HOLM = "holm"
    BH_FDR = "bh_fdr"
    BY_FDR = "by_fdr"


@dataclass
class CorrectionResult:
    method: str
    rejected: np.ndarray
    adjusted_pvalues: np.ndarray
    n_tests: int
    n_rejected: int
    alpha: float
    details: dict = None


class MultipleTestingCorrector:
    def __init__(self, alpha: float = 0.05, method=None):
        self.alpha = alpha
        self.default_method = method

    def correct(self, pvalues: np.ndarray, method = None) -> CorrectionResult:
        if method is None:
            method = self.default_method or CorrectionMethod.BH_FDR
        pvalues = np.asarray(pvalues)
        n = len(pvalues)

        if method == CorrectionMethod.NONE:
            rejected = pvalues < self.alpha
            return CorrectionResult(
                method="none",
                rejected=rejected,
                adjusted_pvalues=pvalues,
                n_tests=n,
                n_rejected=np.sum(rejected),
                alpha=self.alpha,
            )

        if method == CorrectionMethod.BONFERRONI:
            adjusted = np.minimum(pvalues * n, 1.0)
            rejected = adjusted < self.alpha
            return CorrectionResult(
                method="bonferroni",
                rejected=rejected,
                adjusted_pvalues=adjusted,
                n_tests=n,
                n_rejected=np.sum(rejected),
                alpha=self.alpha,
            )

        if method == CorrectionMethod.HOLM:
            return self._holm_correction(pvalues)

        if method == CorrectionMethod.BH_FDR:
            return self._bh_fdr_correction(pvalues)

        if method == CorrectionMethod.BY_FDR:
            return self._by_fdr_correction(pvalues)

        raise ValueError(f"Unknown method: {method}")

    def _holm_correction(self, pvalues: np.ndarray) -> CorrectionResult:
        n = len(pvalues)
        sorted_idx = np.argsort(pvalues)
        sorted_p = pvalues[sorted_idx]

        adjusted = np.zeros_like(pvalues)
        for i, idx in enumerate(sorted_idx):
            adjusted[idx] = min(sorted_p[i] * (n - i), 1.0)

        for i in range(n - 2, -1, -1):
            if adjusted[sorted_idx[i]] > adjusted[sorted_idx[i + 1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i + 1]]

        rejected = adjusted < self.alpha
        return CorrectionResult(
            method="holm",
            rejected=rejected,
            adjusted_pvalues=adjusted,
            n_tests=n,
            n_rejected=np.sum(rejected),
            alpha=self.alpha,
        )

    def _bh_fdr_correction(self, pvalues: np.ndarray) -> CorrectionResult:
        n = len(pvalues)
        sorted_idx = np.argsort(pvalues)
        sorted_p = pvalues[sorted_idx]

        adjusted = np.zeros_like(pvalues)
        for i, idx in enumerate(sorted_idx):
            adjusted[idx] = min(sorted_p[i] * n / (i + 1), 1.0)

        for i in range(n - 2, -1, -1):
            if adjusted[sorted_idx[i]] > adjusted[sorted_idx[i + 1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i + 1]]

        rejected = adjusted < self.alpha
        return CorrectionResult(
            method="bh_fdr",
            rejected=rejected,
            adjusted_pvalues=adjusted,
            n_tests=n,
            n_rejected=np.sum(rejected),
            alpha=self.alpha,
        )

    def _by_fdr_correction(self, pvalues: np.ndarray) -> CorrectionResult:
        n = len(pvalues)
        sorted_idx = np.argsort(pvalues)
        sorted_p = pvalues[sorted_idx]

        c_n = np.sum(1.0 / np.arange(1, n + 1))

        adjusted = np.zeros_like(pvalues)
        for i, idx in enumerate(sorted_idx):
            adjusted[idx] = min(sorted_p[i] * n * c_n / (i + 1), 1.0)

        for i in range(n - 2, -1, -1):
            if adjusted[sorted_idx[i]] > adjusted[sorted_idx[i + 1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i + 1]]

        rejected = adjusted < self.alpha
        return CorrectionResult(
            method="by_fdr",
            rejected=rejected,
            adjusted_pvalues=adjusted,
            n_tests=n,
            n_rejected=np.sum(rejected),
            alpha=self.alpha,
        )

    def correct_all(self, pvalues: np.ndarray) -> dict[str, CorrectionResult]:
        return {
            "none": self.correct(pvalues, CorrectionMethod.NONE),
            "bonferroni": self.correct(pvalues, CorrectionMethod.BONFERRONI),
            "holm": self.correct(pvalues, CorrectionMethod.HOLM),
            "bh_fdr": self.correct(pvalues, CorrectionMethod.BH_FDR),
            "by_fdr": self.correct(pvalues, CorrectionMethod.BY_FDR),
        }


def correct_pvalues(pvalues: np.ndarray, method: str = "bh_fdr", alpha: float = 0.05) -> np.ndarray:
    corrector = MultipleTestingCorrector(alpha)
    method_enum = CorrectionMethod(method.lower())
    return corrector.correct(pvalues, method_enum).adjusted_pvalues


def p_value_from_icir(icir: float, n_periods: int, ddof: int = 1) -> float:
    """Two-sided p-value for an ICIR estimate.

    ICIR is ``mean(IC) / std(IC)``, so its t-statistic is
    ``ICIR * sqrt(n_periods)``. Treating ICIR itself as a z-score
    understates significance by orders of magnitude.
    """
    n = int(n_periods or 0)
    if n < 3 or not icir:
        return 1.0
    t_stat = abs(float(icir)) * math.sqrt(n)
    return float(2.0 * (1.0 - stats.t.cdf(t_stat, df=max(1, n - ddof))))


__all__ = [
    "CorrectionMethod",
    "CorrectionResult",
    "MultipleTestingCorrector",
    "correct_pvalues",
    "p_value_from_icir",
]


if __name__ == "__main__":
    import numpy as np
    corrector = MultipleTestingCorrector(0.05)
    pvals = np.array([0.001, 0.01, 0.03, 0.04, 0.06])
    for method in [CorrectionMethod.BONFERRONI, CorrectionMethod.HOLM, CorrectionMethod.BH_FDR, CorrectionMethod.BY_FDR]:
        result = corrector.correct(np.array([0.001, 0.01, 0.03, 0.04, 0.06]), method)
        print(f"{method.value}: rejected={result.n_rejected}, adj_p={result.adjusted_pvalues}")

    adj = correct_pvalues(np.array([0.001, 0.01, 0.03, 0.04, 0.06]), "bh_fdr", 0.05)
    print(f"correct_pvalues bh_fdr: {adj}")
