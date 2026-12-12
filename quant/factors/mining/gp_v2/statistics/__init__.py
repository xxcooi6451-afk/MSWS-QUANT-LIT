"""GP v2.0 统计模块统一导出"""

from .composite_fitness import (
    CompositeFitnessConfig,
    CompositeFitnessEvaluator,
    CompositeFitnessResult,
    compute_composite_fitness,
)
from .deflated_sharpe import (
    DeflatedSharpeCalculator,
    DeflatedSharpeResult,
    calculate_deflated_sharpe,
    deflated_probabilistic_sharpe_ratio,
    deflated_sharpe_ratio,
    expected_maximum_sharpe,
    probabilistic_sharpe_ratio,
)
from .factor_grading import (
    FactorGrade,
    FactorGradeConfig,
    FactorGrader,
    FactorGradeResult,
    grade_factor,
)
from .multiple_testing import (
    CorrectionMethod,
    CorrectionResult,
    MultipleTestingCorrector,
    correct_pvalues,
)
from .regime_stability import (
    RegimeConfig,
    RegimeDetector,
    RegimeStabilityAnalyzer,
    RegimeStabilityResult,
    analyze_regime_stability,
)

__all__ = [
    # multiple_testing
    "CorrectionMethod",
    "CorrectionResult",
    "MultipleTestingCorrector",
    "correct_pvalues",
    # deflated_sharpe
    "expected_maximum_sharpe",
    "deflated_sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "deflated_probabilistic_sharpe_ratio",
    "DeflatedSharpeResult",
    "DeflatedSharpeCalculator",
    "calculate_deflated_sharpe",
    # regime_stability
    "RegimeConfig",
    "RegimeStabilityResult",
    "RegimeDetector",
    "RegimeStabilityAnalyzer",
    "analyze_regime_stability",
    # composite_fitness
    "CompositeFitnessConfig",
    "CompositeFitnessResult",
    "CompositeFitnessEvaluator",
    "compute_composite_fitness",
    # factor_grading
    "FactorGrade",
    "FactorGradeConfig",
    "FactorGradeResult",
    "FactorGrader",
    "grade_factor",
]

