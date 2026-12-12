"""Advanced Factor Mining 2.0 - Unified Exports.

Expression Tree GP, Bayesian Optimization, MCTS Search,
Distributed Computing, Statistical Corrections, Purged K-Fold CV,
Ensemble Mining, High-level Pipeline.
"""
from __future__ import annotations

# Vectorized Config (from gp_v2)
from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
    VectorizedConfig as VectorizedConfig,
)

# Bayesian Optimization Search
from .bayes_search import (
    BayesianFactorMiner,
)

# Distributed Computing
from .distributed import (
    DASK_AVAILABLE,
    OPTUNA_AVAILABLE,
    RAY_AVAILABLE,
    DistributedFactorEvaluator,
)

# Ensemble Miner
from .ensemble import (
    EnsembleFactorMiner,
)

# Expression Evaluator
from .expression_evaluator import (
    ExpressionEvaluator,
)

# Expression Tree GP Framework
from .expression_tree import (
    GRAMMAR,
    ExpressionGenerator,
    ExpressionValidationError,
    ExprNode,
    NodeType,
    detect_lookahead,
    infer_type,
    parse_expression,
    validate_and_detect,
    validate_expression,
)

# Factor prompt catalog (absorbed from lightgbm_quant_2026)
from .factor_prompt_catalog import (
    FactorPromptTheme,
    get_theme,
    list_theme_titles,
    load_themes,
    theme_extra_instructions,
)

# GP Search Adapter
from .gp_adapter import (
    GPConfig,
    GPFactorMiner,
    GPIndividual,
)

# LLM Factor Proposer (Phase 3.2)
from .llm_proposer import (
    ClusterSummary,
    FactorProposal,
    FactorProposer,
    ProposalConfig,
    ProposalOutcome,
    ProposalParseError,
    ProposalUnavailableError,
    annotate_factor_clusters,
    build_cluster_messages,
    build_proposal_messages,
    canonicalize,
    cluster_proposals,
    dedupe_proposals,
    fallback_candidates,
    gp_v2_fallback_candidates,
    load_cluster_report,
    name_factor_clusters,
    parse_proposals,
    propose_and_seed,
    propose_gp_v2_seeds,
    resolve_factor_root,
    screen_proposals,
    seed_gp_population,
    to_gp_v2_seed,
    validate_proposal,
    write_cluster_report,
)

# MCTS Search
from .mcts_search import (
    MCTSFactorMiner,
    MCTSNode,
)

# High-level Pipeline
from .pipeline import (
    run_advanced_factor_mining,
)

# Purged K-Fold CV
from .purged_cv import (
    PurgedKFold,
    purged_kfold_cv_score,
)

# Statistical Corrections
from .statistical_corrections import (
    apply_multiple_testing_correction,
    benjamini_hochberg_fdr,
    bonferroni_correction,
    holm_bonferroni_correction,
)

# Unified Evaluator
from .unified_evaluator import (
    FactorMetrics,
    UnifiedEvaluator,
    evaluate_expression,
)

__all__ = [
    # Expression Tree
    "NodeType",
    "ExprNode",
    "GRAMMAR",
    "ExpressionGenerator",
    "parse_expression",
    "ExpressionValidationError",
    "infer_type",
    "validate_expression",
    "detect_lookahead",
    "validate_and_detect",
    # Unified Evaluator
    "FactorMetrics",
    "UnifiedEvaluator",
    "evaluate_expression",
    # GP Search Adapter
    "GPConfig",
    "GPIndividual",
    "GPFactorMiner",
    # Evaluator
    "ExpressionEvaluator",
    # Bayesian Search
    "BayesianFactorMiner",
    # MCTS Search
    "MCTSNode",
    "MCTSFactorMiner",
    # Distributed
    "DistributedFactorEvaluator",
    "RAY_AVAILABLE",
    "DASK_AVAILABLE",
    "OPTUNA_AVAILABLE",
    # Statistical Corrections
    "benjamini_hochberg_fdr",
    "bonferroni_correction",
    "holm_bonferroni_correction",
    "apply_multiple_testing_correction",
    # Purged CV
    "PurgedKFold",
    "purged_kfold_cv_score",
    # Ensemble
    "EnsembleFactorMiner",
    # Pipeline
    "run_advanced_factor_mining",
    # Factor prompt catalog
    "FactorPromptTheme",
    "get_theme",
    "list_theme_titles",
    "load_themes",
    "theme_extra_instructions",
    # LLM Factor Proposer
    "FactorProposal",
    "ClusterSummary",
    "FactorProposer",
    "ProposalConfig",
    "ProposalOutcome",
    "ProposalParseError",
    "ProposalUnavailableError",
    "build_proposal_messages",
    "build_cluster_messages",
    "parse_proposals",
    "validate_proposal",
    "canonicalize",
    "dedupe_proposals",
    "fallback_candidates",
    "gp_v2_fallback_candidates",
    "to_gp_v2_seed",
    "screen_proposals",
    "propose_gp_v2_seeds",
    "name_factor_clusters",
    "cluster_proposals",
    "resolve_factor_root",
    "write_cluster_report",
    "load_cluster_report",
    "annotate_factor_clusters",
    "seed_gp_population",
    "propose_and_seed",
]
