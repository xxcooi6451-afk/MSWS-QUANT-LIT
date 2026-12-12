"""多因子组合加权模块
实现：
- ICIR 加权
- 风险平价
- 均值-方差
- 最大夏普
- 等权
- 最小方差
- 自定义组合"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy import optimize


class WeightingScheme(Enum):
    """加权方案枚举"""

    EQUAL = "equal"
    ICIR = "icir"
    RISK_PARITY = "risk_parity"
    MEAN_VARIANCE = "mean_variance"
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    CUSTOM = "custom"
    INVERSE_VOL = "inverse_vol"
    INVERSE_CORR = "inverse_corr"
    HIERARCHICAL_RISK_PARITY = "hrp"


@dataclass
class WeightingConfig:
    """加权配置"""

    scheme: WeightingScheme = WeightingScheme.EQUAL
    max_weight: float = 0.3
    min_weight: float = 0.0
    target_volatility: float = 0.15
    risk_aversion: float = 3.0
    long_only: bool = True
    transaction_cost: float = 0.001
    turnover_penalty: float = 0.0

    # 风险平价参数
    risk_budget: np.ndarray | None = None

    # 均值-方差参数
    expected_returns: np.ndarray | None = None

    # 最大夏普参数
    risk_free_rate: float = 0.02

    # 分层风险平价参数
    linkage: str = "ward"
    distance_metric: str = "correlation"

    # 正则化
    ridge_lambda: float = 1e-4
    shrinkage: float = 0.5


@dataclass
class WeightingResult:
    """加权结果"""

    weights: np.ndarray
    scheme: WeightingScheme
    success: bool
    message: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    iterations: int = 0
    objective_value: float = 0.0


class BaseWeighter:
    """加权器基类"""

    def __init__(self, config: WeightingConfig):
        self.config = config

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        raise NotImplementedError

    def _apply_constraints(self, weights: np.ndarray) -> np.ndarray:
        """应用权重约束"""
        if self.config.long_only:
            weights = np.maximum(weights, 0)

        weights = np.clip(weights, self.config.min_weight, self.config.max_weight)

        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones_like(weights) / len(weights)

        return weights


class EqualWeighter(BaseWeighter):
    """等权加权"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]
        weights = np.ones(n) / n
        weights = self._apply_constraints(weights)
        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.EQUAL,
            success=True,
            stats={"concentration": float(np.sum(weights**2))},
        )


class ICIRWeighter(BaseWeighter):
    """ICIR 加权：权重与 ICIR 成正比"""

    def weight(
        self, cov_matrix: np.ndarray, icir_values: np.ndarray, **kwargs
    ) -> WeightingResult:
        del kwargs
        cov_matrix.shape[0]

        # 只保留正 ICIR
        icir_pos = np.maximum(icir_values, 0)

        if icir_pos.sum() == 0:
            # 全部非正，回退到等权
            return EqualWeighter(self.config).weight(cov_matrix)

        weights = icir_pos / icir_pos.sum()
        weights = self._apply_constraints(weights)

        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.ICIR,
            success=True,
            stats={
                "concentration": float(np.sum(weights**2)),
                "icir_weighted": True,
                "original_icir": icir_values.tolist(),
            },
        )


class InverseVolWeighter(BaseWeighter):
    """逆波动率加权"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        vol = np.sqrt(np.diag(cov_matrix))
        inv_vol = 1.0 / (vol + 1e-8)
        weights = inv_vol / inv_vol.sum()
        weights = self._apply_constraints(weights)

        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.INVERSE_VOL,
            success=True,
            stats={
                "concentration": float(np.sum(weights**2)),
                "vol": vol.tolist(),
            },
        )


class InverseCorrWeighter(BaseWeighter):
    """逆相关性加权 (去相关加权)"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        vol = np.sqrt(np.diag(cov_matrix))
        corr = cov_matrix / np.outer(vol, vol)
        np.fill_diagonal(corr, 0)  # 对角线置 0

        # 平均相关性作为权重基础
        avg_corr = np.mean(np.abs(corr), axis=1)
        weights = 1.0 / (1.0 + avg_corr)
        weights = weights / weights.sum()
        weights = self._apply_constraints(weights)

        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.INVERSE_CORR,
            success=True,
            stats={
                "concentration": float(np.sum(weights**2)),
                "avg_corr": avg_corr.tolist(),
            },
        )


class RiskParityWeighter(BaseWeighter):
    """风险平价加权"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]

        # 目标风险预算
        risk_budget = self.config.risk_budget
        if risk_budget is None:
            risk_budget = np.ones(n) / n
        else:
            risk_budget = risk_budget / risk_budget.sum()

        def risk_parity_objective(w):
            port_vol = np.sqrt(w @ cov_matrix @ w)
            if port_vol == 0:
                return 1e6
            mrc = (cov_matrix @ w) / port_vol  # 边际风险贡献
            rc = w * mrc  # 风险贡献
            target_rc = port_vol * risk_budget
            return np.sum((rc - target_rc) ** 2)

        w0 = np.ones(n) / n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            risk_parity_objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-12},
        )

        if result.success:
            weights = result.x
            weights = self._apply_constraints(weights)
            return WeightingResult(
                weights=weights,
                scheme=WeightingScheme.RISK_PARITY,
                success=True,
                iterations=result.nit,
                objective_value=result.fun,
                stats={
                    "concentration": float(np.sum(weights**2)),
                    "risk_budget": risk_budget.tolist(),
                },
            )
        weights = self._apply_constraints(w0)
        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.RISK_PARITY,
            success=False,
            message=result.message,
            stats={},
        )


class MeanVarianceWeighter(BaseWeighter):
    """均值-方差加权"""

    def weight(
        self,
        cov_matrix: np.ndarray,
        expected_returns: np.ndarray | None = None,
        **kwargs,
    ) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]
        mu = (
            expected_returns
            if expected_returns is not None
            else self.config.expected_returns
        )

        if mu is None:
            # 默认假设等预期收益
            mu = np.ones(n) * 0.1

        def objective(w):
            port_ret = w @ mu
            port_var = w @ cov_matrix @ w
            return port_var - self.config.risk_aversion * port_ret

        w0 = np.ones(n) / n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000},
        )

        if result.success:
            weights = self._apply_constraints(result.x)
            port_ret = weights @ mu
            port_vol = np.sqrt(weights @ cov_matrix @ weights)
            return WeightingResult(
                weights=weights,
                scheme=WeightingScheme.MEAN_VARIANCE,
                success=True,
                iterations=result.nit,
                objective_value=result.fun,
                stats={
                    "concentration": float(np.sum(weights**2)),
                    "expected_return": float(port_ret),
                    "expected_vol": float(port_vol),
                    "sharpe": float(port_ret / port_vol) if port_vol > 0 else 0,
                },
            )
        weights = self._apply_constraints(w0)
        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.MEAN_VARIANCE,
            success=False,
            message=result.message,
            stats={},
        )


class MaxSharpeWeighter(BaseWeighter):
    """最大夏普比率加权"""

    def weight(
        self,
        cov_matrix: np.ndarray,
        expected_returns: np.ndarray | None = None,
        **kwargs,
    ) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]
        mu = (
            expected_returns
            if expected_returns is not None
            else self.config.expected_returns
        )

        if mu is None:
            mu = np.ones(n) * 0.1

        def neg_sharpe(w):
            port_ret = w @ mu
            port_vol = np.sqrt(w @ cov_matrix @ w)
            if port_vol == 0:
                return 1e6
            return -(port_ret - self.config.risk_free_rate) / port_vol

        w0 = np.ones(n) / n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            neg_sharpe,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000},
        )

        if result.success:
            weights = self._apply_constraints(result.x)
            port_ret = weights @ mu
            port_vol = np.sqrt(weights @ cov_matrix @ weights)
            return WeightingResult(
                weights=weights,
                scheme=WeightingScheme.MAX_SHARPE,
                success=True,
                iterations=result.nit,
                objective_value=-result.fun,
                stats={
                    "concentration": float(np.sum(weights**2)),
                    "expected_return": float(port_ret),
                    "expected_vol": float(port_vol),
                    "sharpe": float((port_ret - self.config.risk_free_rate) / port_vol)
                    if port_vol > 0
                    else 0,
                },
            )
        weights = self._apply_constraints(w0)
        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.MAX_SHARPE,
            success=False,
            message=result.message,
            stats={},
        )


class MinVarianceWeighter(BaseWeighter):
    """最小方差加权"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]

        def objective(w):
            return w @ cov_matrix @ w

        w0 = np.ones(n) / n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000},
        )

        if result.success:
            weights = self._apply_constraints(result.x)
            port_vol = np.sqrt(weights @ cov_matrix @ weights)
            return WeightingResult(
                weights=weights,
                scheme=WeightingScheme.MIN_VARIANCE,
                success=True,
                iterations=result.nit,
                objective_value=result.fun,
                stats={
                    "concentration": float(np.sum(weights**2)),
                    "expected_vol": float(port_vol),
                },
            )
        weights = self._apply_constraints(w0)
        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.MIN_VARIANCE,
            success=False,
            message=result.message,
            stats={},
        )


class HierarchicalRiskParityWeighter(BaseWeighter):
    """分层风险平价 (HRP) 加权 - 基于 Lopez de Prado 2016"""

    def weight(self, cov_matrix: np.ndarray, **kwargs) -> WeightingResult:
        del kwargs
        n = cov_matrix.shape[0]

        # 1. 计算相关矩阵
        vol = np.sqrt(np.diag(cov_matrix))
        corr = cov_matrix / np.outer(vol, vol)
        np.fill_diagonal(corr, 1.0)

        # 2. 距离矩阵
        dist = np.sqrt(0.5 * (1 - corr))
        np.fill_diagonal(dist, 0)

        # 3. 层次聚类
        from scipy.cluster.hierarchy import linkage

        linkage_matrix = linkage(
            dist, method=self.config.linkage, metric=self.config.distance_metric
        )

        # 4. 递归分割分配权重
        def get_quasi_diag(linkage_matrix):
            """获取准对角化顺序"""
            n_clusters = linkage_matrix.shape[0] + 1
            clusters = [[i] for i in range(n_clusters)]

            for i in range(n_clusters - 1):
                c1, c2 = int(linkage_matrix[i, 0]), int(linkage_matrix[i, 1])
                clusters[c1].extend(clusters[c2])
                clusters[c2] = []

            return [item for cluster in clusters for item in cluster if cluster]

        sorted_indices = get_quasi_diag(linkage_matrix)

        # 5. 递归二分分配
        def get_recursive_weights(cov_subset, indices):
            if len(indices) == 1:
                return np.array([1.0])

            # 分割
            mid = len(indices) // 2
            left_idx = indices[:mid]
            right_idx = indices[mid:]

            # 计算各簇方差
            left_var = np.sum(cov_subset[np.ix_(left_idx, left_idx)])
            right_var = np.sum(cov_subset[np.ix_(right_idx, right_idx)])

            # 反方差加权
            total_var = left_var + right_var
            alpha = 0.5 if total_var == 0 else 1 - left_var / total_var

            left_w = get_recursive_weights(cov_subset, left_idx) * alpha
            right_w = get_recursive_weights(cov_subset, right_idx) * (1 - alpha)

            return np.concatenate([left_w, right_w])

        # 按聚类顺序重排协方差矩阵
        sorted_cov = cov_matrix[np.ix_(sorted_indices, sorted_indices)]
        sorted_weights = get_recursive_weights(sorted_cov, sorted_indices)

        # 恢复原始顺序
        weights = np.zeros(n)
        weights[sorted_indices] = sorted_weights
        weights = self._apply_constraints(weights)

        port_vol = np.sqrt(weights @ cov_matrix @ weights)

        return WeightingResult(
            weights=weights,
            scheme=WeightingScheme.HIERARCHICAL_RISK_PARITY,
            success=True,
            stats={
                "concentration": float(np.sum(weights**2)),
                "expected_vol": float(port_vol),
            },
        )


def combine_factors(
    factor_weights: dict[str, np.ndarray],
    combination_method: str = "equal",
    meta_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """组合多个加权结果

    Args:
        factor_weights: {scheme_name: weights} 字典
        combination_method: "equal", "weighted", "sharpe_weighted"
        meta_weights: {scheme_name: weight} 元权重

    Returns:
        combined_weights: 组合后的权重
    """
    schemes = list(factor_weights.keys())
    n = len(next(iter(factor_weights.values())))

    if combination_method == "equal":
        weights = np.zeros(n)
        for w in factor_weights.values():
            weights += w
        weights = weights / len(schemes)

    elif combination_method == "weighted":
        if meta_weights is None:
            meta_weights = dict.fromkeys(schemes, 1.0)
        total_meta = sum(meta_weights.values())
        weights = np.zeros(n)
        for s, w in factor_weights.items():
            weights += w * meta_weights.get(s, 0)
        weights = weights / total_meta

    elif combination_method == "sharpe_weighted":
        # 这里需要每个方案的夏普比率，简化为等权
        weights = np.zeros(n)
        for w in factor_weights.values():
            weights += w
        weights = weights / len(schemes)

    else:
        raise ValueError(f"Unknown combination method: {combination_method}")

    # 归一化
    weights = np.maximum(weights, 0)
    if weights.sum() > 0:
        weights = weights / weights.sum()

    return weights


def get_weighter(scheme: WeightingScheme, config: WeightingConfig) -> BaseWeighter:
    """工厂函数：获取加权器实例"""
    weighters = {
        WeightingScheme.EQUAL: EqualWeighter,
        WeightingScheme.ICIR: ICIRWeighter,
        WeightingScheme.INVERSE_VOL: InverseVolWeighter,
        WeightingScheme.INVERSE_CORR: InverseCorrWeighter,
        WeightingScheme.RISK_PARITY: RiskParityWeighter,
        WeightingScheme.MEAN_VARIANCE: MeanVarianceWeighter,
        WeightingScheme.MAX_SHARPE: MaxSharpeWeighter,
        WeightingScheme.MIN_VARIANCE: MinVarianceWeighter,
        WeightingScheme.HIERARCHICAL_RISK_PARITY: HierarchicalRiskParityWeighter,
    }

    if scheme not in weighters:
        raise ValueError(f"Unknown weighting scheme: {scheme}")

    return weighters[scheme](config)


def run_weighting(
    cov_matrix: np.ndarray,
    scheme: WeightingScheme,
    config: WeightingConfig | None = None,
    **kwargs,
) -> WeightingResult:
    """便捷函数：执行加权"""
    config = config or WeightingConfig(scheme=scheme)
    weighter = get_weighter(scheme, config)
    return weighter.weight(cov_matrix, **kwargs)


__all__ = [
    "WeightingScheme",
    "WeightingConfig",
    "WeightingResult",
    "BaseWeighter",
    "EqualWeighter",
    "ICIRWeighter",
    "InverseVolWeighter",
    "InverseCorrWeighter",
    "RiskParityWeighter",
    "MeanVarianceWeighter",
    "MaxSharpeWeighter",
    "MinVarianceWeighter",
    "HierarchicalRiskParityWeighter",
    "combine_factors",
    "get_weighter",
    "run_weighting",
]
