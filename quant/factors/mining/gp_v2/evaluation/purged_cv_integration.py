"""Purged CV 集成 V2 兼容性存根

提供与旧版 purged_cv_integration 兼容的接口，内部委托给非 V2 实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PurgedCVResult:
    """Purged CV 结果 V2 兼容"""

    factor_name: str
    icir_mean: float
    icir_std: float
    icir_sharpe: float
    oos_icir: float
    stability: float
    fold_results: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "icir_mean": self.icir_mean,
            "icir_std": self.icir_std,
            "icir_sharpe": self.icir_sharpe,
            "oos_icir": self.oos_icir,
            "stability": self.stability,
            "fold_results": self.fold_results,
        }


@dataclass
class CombinatorialPurgedCVResult:
    """组合 Purged CV 结果 V2 兼容"""

    factor_name: str
    cpcv_icir_mean: float
    cpcv_icir_std: float
    cpcv_icir_sharpe: float
    path_results: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "cpcv_icir_mean": self.cpcv_icir_mean,
            "cpcv_icir_std": self.cpcv_icir_std,
            "cpcv_icir_sharpe": self.cpcv_icir_sharpe,
            "path_results": self.path_results,
        }


class PurgedCVIntegration:
    """Purged CV 集成 V2 兼容接口"""

    def __init__(self, config=None):
        self.config = config or {}

    def evaluate(
        self,
        factor_panel,
        forward_returns,
        factor_name="factor",
        n_splits=5,
        purge_gap=10,
    ):
        # 委托给非 V2 实现
        from quant.factors.mining.purged_cv import run_purged_kfold_cv

        result = run_purged_kfold_cv(
            factor_panel=factor_panel,
            returns_panel=forward_returns,
            n_splits=n_splits,
            purge_gap=purge_gap,
        )
        return PurgedCVResult(
            factor_name=factor_name,
            icir_mean=result.get("icir_mean", 0.0),
            icir_std=result.get("icir_std", 0.0),
            icir_sharpe=result.get("icir_sharpe", 0.0),
            oos_icir=result.get("oos_icir", 0.0),
            stability=result.get("stability", 0.0),
            fold_results=result.get("fold_results", []),
        )


def run_purged_cv_v2(
    factor_panel, forward_returns, factor_name="factor", n_splits=5, purge_gap=10
):
    """运行 Purged CV V2 兼容接口"""
    from quant.factors.mining.purged_cv import run_purged_kfold_cv

    result = run_purged_kfold_cv(
        factor_panel=factor_panel,
        returns_panel=forward_returns,
        n_splits=n_splits,
        purge_gap=purge_gap,
    )
    return PurgedCVResult(
        factor_name=factor_name,
        icir_mean=result.get("icir_mean", 0.0),
        icir_std=result.get("icir_std", 0.0),
        icir_sharpe=result.get("icir_sharpe", 0.0),
        oos_icir=result.get("oos_icir", 0.0),
        stability=result.get("stability", 0.0),
        fold_results=result.get("fold_results", []),
    )


def run_combinatorial_purged_cv_v2(
    factor_panel,
    forward_returns,
    factor_name="factor",
    n_splits=5,
    purge_gap=10,
    n_combinations=10,
):
    """运行组合 Purged CV V2 兼容接口"""
    from quant.factors.mining.purged_cv import run_combinatorial_purged_kfold_cv

    result = run_combinatorial_purged_kfold_cv(
        factor_panel=factor_panel,
        returns_panel=forward_returns,
        n_splits=n_splits,
        purge_gap=purge_gap,
        n_combinations=n_combinations,
    )
    return CombinatorialPurgedCVResult(
        factor_name=factor_name,
        cpcv_icir_mean=result.get("cpcv_icir_mean", 0.0),
        cpcv_icir_std=result.get("cpcv_icir_std", 0.0),
        cpcv_icir_sharpe=result.get("cpcv_icir_sharpe", 0.0),
        path_results=result.get("path_results", []),
    )
