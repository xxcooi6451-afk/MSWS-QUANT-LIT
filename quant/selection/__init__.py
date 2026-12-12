"""Selection Module.

Complete stock selection pipeline: Factor computation -> Orthogonalization ->
Scoring -> Portfolio Construction -> Validation
"""
from __future__ import annotations

from .constructor import (
    OptimizerConstructor,
    PortfolioConstructor,
    RiskBudgetConstructor,
    SectorNeutralConstructor,
    TopNConstructor,
    WeightedConstructor,
    create_constructor,
)
from .factor_pipeline import (
    FactorPipeline,
    FactorValues,
    create_pipeline,
)
from .factor_policy import (
    FactorCandidate,
    FactorDecision,
    FactorPolicyConfig,
    StrategyBlueprint,
    blueprint_from_results,
    build_strategy_blueprint,
    grade_name,
    grade_rank,
)
from .orthogonalizer import (
    FactorOrthogonalizer,
    GramSchmidtOrthogonalizer,
    ICOrthogonalizer,
    NoOrthogonalizer,
    PCACorrection,
    create_orthogonalizer,
)
from .scorer import (
    EqualWeightScorer,
    FactorScorer,
    ICWeightedScorer,
    RegressionScorer,
    RiskParityScorer,
    create_scorer,
)
from .signal_fusion import (
    DecisionBundle,
    SignalContribution,
    SignalSource,
    fuse_decision,
    fuse_signals,
    signals_from_analyst_reports,
    signals_from_score_map,
)
from .stock_selector import (
    OrthogonalMethod,
    SelectionResult,
    SelectorConfig,
    StockSelector,
    WeightMethod,
    create_selector,
)
from .tradability import (
    RejectionReason,
    SymbolSnapshot,
    TradabilityResult,
    TradabilityRules,
    classify_symbol,
    filter_tradable,
    is_st_name,
    limit_pct_for_symbol,
)
from .validator import (
    ValidationResult,
    WalkForwardConfig,
    WalkForwardResult,
    WalkForwardValidator,
    create_validator,
)

__all__ = [
    "StockSelector",
    "SelectorConfig",
    "SelectionResult",
    "create_selector",
    "WeightMethod",
    "OrthogonalMethod",
    "FactorOrthogonalizer",
    "NoOrthogonalizer",
    "PCACorrection",
    "GramSchmidtOrthogonalizer",
    "ICOrthogonalizer",
    "create_orthogonalizer",
    "FactorScorer",
    "EqualWeightScorer",
    "ICWeightedScorer",
    "RiskParityScorer",
    "RegressionScorer",
    "create_scorer",
    "PortfolioConstructor",
    "TopNConstructor",
    "WeightedConstructor",
    "RiskBudgetConstructor",
    "SectorNeutralConstructor",
    "OptimizerConstructor",
    "create_constructor",
    "FactorPipeline",
    "FactorValues",
    "create_pipeline",
    "WalkForwardValidator",
    "WalkForwardConfig",
    "ValidationResult",
    "WalkForwardResult",
    "create_validator",
    "SignalSource",
    "SignalContribution",
    "DecisionBundle",
    "signals_from_analyst_reports",
    "signals_from_score_map",
    "fuse_signals",
    "fuse_decision",
    "RejectionReason",
    "SymbolSnapshot",
    "TradabilityResult",
    "TradabilityRules",
    "classify_symbol",
    "filter_tradable",
    "is_st_name",
    "limit_pct_for_symbol",
    "FactorCandidate",
    "FactorDecision",
    "FactorPolicyConfig",
    "StrategyBlueprint",
    "blueprint_from_results",
    "build_strategy_blueprint",
    "grade_name",
    "grade_rank",
]
