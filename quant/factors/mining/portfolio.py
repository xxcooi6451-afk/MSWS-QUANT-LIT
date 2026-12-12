"""多因子组合优化 - M3: Multi-factor Portfolio。

提供：
- PCA/ICA 去相关分解
- 风险中性化 (行业、风格、市场)
- ICIR/均值方差/风险预算 权重优化
- 换手率控制和交易成本建模
- 组合绩效评估
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional
import warnings, Optional

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import minimize

if TYPE_CHECKING:
    from quant.factors.mining.ic_evaluator import ICReport

# ─── 数据结构 ────────────────────────────────────────────────────────────────

@dataclass
class FactorData:
    """因子数据容器。"""
    name: str
    values: pd.DataFrame  # (n_dates, n_assets)
    ic_report: ICReport | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_series(self, date: pd.Timestamp) -> pd.Series:
        """获取某日期的横截面数据。"""
        if date in self.values.index:
            return self.values.loc[date].dropna()
        return pd.Series(dtype=float)


@dataclass
class RiskModel:
    """风险模型。"""
    factor_names: list[str]
    factor_cov: pd.DataFrame  # 因子协方差矩阵
    specific_risk: pd.Series  # 残差方差
    factor_exposure: pd.DataFrame  # 因子暴露 (n_assets, n_factors)
    date: pd.Timestamp

    def get_cov_matrix(self) -> pd.DataFrame:
        """获取完整协方差矩阵: F * cov(F) * F.T + D"""
        B = self.factor_exposure.loc[:, self.factor_names].values
        F_cov = self.factor_cov.values
        D = np.diag(self.specific_risk.values)
        cov = B @ F_cov @ B.T + D
        return pd.DataFrame(cov, index=self.factor_exposure.index, columns=self.factor_exposure.index)


@dataclass
class PortfolioResult:
    """组合优化结果。"""
    weights: pd.Series  # 权重
    expected_return: float
    expected_risk: float
    sharpe_ratio: float
    turnover: float
    transaction_cost: float
    net_sharpe: float
    factor_exposure: pd.Series
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── PCA/ICA 去相关 ──────────────────────────────────────────────────────────

class FactorDecomposer:
    """因子分解器 - PCA/ICA 去相关。"""

    def __init__(
        self,
        n_components: int | None = None,
        method: str = "pca",  # "pca", "ica", "fa"
        whiten: bool = True,
        random_state: int | None = None,
    ):
        self.n_components = n_components
        self.method = method.lower()
        self.whiten = whiten
        self.random_state = random_state
        self._model: Optional[Any] = None
        self._components: Optional[pd.DataFrame] = None
        self._explained_variance: Optional[np.ndarray] = None
        self._mean: Optional[pd.Series] = None
        self._std: Optional[pd.Series] = None

    def fit(self, factor_matrix: pd.DataFrame) -> "FactorDecomposer":
        """拟合分解模型。

        factor_matrix: (n_samples, n_factors) 或 (n_dates, n_factors)
        """
        # 标准化
        self._mean = factor_matrix.mean()
        self._std = factor_matrix.std().replace(0, 1)
        X = (factor_matrix - self._mean) / self._std

        if self.method == "pca":
            from sklearn.decomposition import PCA
            n_comp = self.n_components or min(X.shape)
            self._model = PCA(n_components=n_comp, whiten=self.whiten, random_state=self.random_state)
            self._model.fit(X)
            self._components = pd.DataFrame(
                self._model.components_.T,
                index=factor_matrix.columns,
                columns=[f"PC{i+1}" for i in range(self._model.n_components_)]
            )
            self._explained_variance = self._model.explained_variance_ratio_

        elif self.method == "ica":
            from sklearn.decomposition import FastICA
            n_comp = self.n_components or min(X.shape)
            # FastICA whiten parameter: 'unit-variance' (default), 'arbitrary-variance', or False
            whiten_param = 'unit-variance' if self.whiten else False
            self._model = FastICA(n_components=n_comp, whiten=whiten_param, random_state=self.random_state, max_iter=1000)
            self._model.fit(X)
            self._components = pd.DataFrame(
                self._model.mixing_,
                index=factor_matrix.columns,
                columns=[f"IC{i+1}" for i in range(self._model.mixing_.shape[1])]
            )
            # ICA 没有 explained_variance
            self._explained_variance = np.ones(n_comp) / n_comp

        elif self.method == "fa":
            from sklearn.decomposition import FactorAnalysis
            n_comp = self.n_components or min(X.shape)
            self._model = FactorAnalysis(n_components=n_comp, random_state=self.random_state)
            self._model.fit(X)
            self._components = pd.DataFrame(
                self._model.components_.T,
                index=factor_matrix.columns,
                columns=[f"FA{i+1}" for i in range(n_comp)]
            )
            self._explained_variance = np.ones(n_comp) / n_comp

        else:
            raise ValueError(f"Unknown method: {self.method}")

        return self

    def transform(self, factor_matrix: pd.DataFrame) -> pd.DataFrame:
        """转换到主成分/独立成分空间。"""
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X = (factor_matrix - self._mean) / self._std
        transformed = self._model.transform(X)
        return pd.DataFrame(
            transformed,
            index=factor_matrix.index,
            columns=self._components.columns
        )

    def inverse_transform(self, transformed: pd.DataFrame) -> pd.DataFrame:
        """Map decomposed components back to the original factor space.

        Feature names come from the fitted loadings; referencing the ``fit``
        parameter here raised NameError on every call.
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        reconstructed = self._model.inverse_transform(transformed.values)
        return pd.DataFrame(
            reconstructed * self._std.values + self._mean.values,
            index=transformed.index,
            columns=self._components.index,
        )

    def get_orthogonal_factors(self, factor_matrix: pd.DataFrame) -> pd.DataFrame:
        """获取正交化后的因子（去相关）。"""
        transformed = self.transform(factor_matrix)
        # 如果 whiten=True，已经正交；否则需要进一步处理
        if self.whiten:
            return transformed
        # 手动正交化
        cov = transformed.cov()
        eigvals, eigvecs = linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-10)
        whitening = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        orthogonal = transformed @ whitening
        return pd.DataFrame(orthogonal, index=transformed.index, columns=transformed.columns)

    def get_factor_loadings(self) -> pd.DataFrame:
        """获取因子载荷矩阵。"""
        return self._components.copy()

    def get_explained_variance(self) -> np.ndarray:
        """获取解释方差比。"""
        return self._explained_variance.copy()


# ─── 风险中性化 ──────────────────────────────────────────────────────────────

class RiskNeutralizer:
    """风险中性化器。

    支持：
    - 行业中性化
    - 风格中性化 (size, value, momentum, quality, volatility)
    - 市场中性化 (Beta 中性)
    - 自定义风险因子中性化
    """

    def __init__(
        self,
        method: str = "regression",  # "regression", "projection", "zscore"
        risk_factors: dict[str, pd.DataFrame] | None = None,
    ):
        """
        risk_factors: {factor_name: exposure_matrix (n_assets, n_dates or n_assets)}
        """
        self.method = method
        self.risk_factors: dict[str, pd.DataFrame] = risk_factors or {}

    def add_risk_factor(self, name: str, exposure: pd.DataFrame) -> None:
        """添加风险因子暴露。"""
        self.risk_factors[name] = exposure

    def neutralize(
        self,
        factor_values: pd.Series,
        date: pd.Timestamp,
        risk_names: list[str] | None = None,
    ) -> pd.Series:
        """对单期因子值进行中性化。

        factor_values: 该日期的横截面因子值 (n_assets,)
        """
        if factor_values.empty:
            return factor_values

        assets = factor_values.index
        y = factor_values.values

        # 构建设计矩阵
        X_list = [np.ones(len(assets))]  # 截距项 (市场中性)
        factor_names = ["market"]

        if risk_names is None:
            risk_names = list(self.risk_factors.keys())

        for rname in risk_names:
            if rname in self.risk_factors:
                exposure = self.risk_factors[rname]
                # 检查是否为时间不变的风险因子
                has_date_index = isinstance(exposure.index, pd.DatetimeIndex)
                has_date_columns = isinstance(exposure.columns, pd.DatetimeIndex)
                is_time_invariant = self.method == "zscore" or (not has_date_index and not has_date_columns)

                if is_time_invariant:
                    # 时间不变的风险因子，直接使用
                    if assets.isin(exposure.index).all():
                        x = exposure.loc[assets].values
                        # 如果返回的是 DataFrame (多列)，取第一列或平均
                        if x.ndim > 1:
                            x = x[:, 0] if x.shape[1] == 1 else x.mean(axis=1)
                    elif assets.isin(exposure.columns).all():
                        x = exposure.loc[:, assets].values
                        if x.ndim > 1:
                            x = x[0, :] if x.shape[0] == 1 else x.mean(axis=0)
                    else:
                        continue
                elif date in exposure.columns:
                    x = exposure.loc[assets, date].values
                elif date in exposure.index:
                    x = exposure.loc[date, assets].values
                else:
                    # 找最近的日期
                    avail_dates = exposure.columns if date in exposure.columns else exposure.index
                    closest = min(avail_dates, key=lambda d: abs(pd.Timestamp(d) - date))
                    if closest in exposure.columns:
                        x = exposure.loc[assets, closest].values
                    else:
                        x = exposure.loc[closest, assets].values
                x = pd.Series(x, index=assets).fillna(x.mean()).values
                X_list.append(x)
                factor_names.append(rname)

        X = np.column_stack(X_list)

        if self.method == "regression":
            # OLS 回归残差
            try:
                beta = linalg.lstsq(X, y, cond=None)[0]
                residuals = y - X @ beta
                return pd.Series(residuals, index=assets, name=factor_values.name)
            except (np.linalg.LinAlgError, ValueError):
                return factor_values

        elif self.method == "projection":
            # 投影到正交补空间
            try:
                Q, _ = linalg.qr(X, mode="economic")
                proj = Q @ Q.T
                residuals = y - proj @ y
                return pd.Series(residuals, index=assets, name=factor_values.name)
            except Exception:
                return factor_values

        elif self.method == "zscore":
            # 分组 Z-score 标准化
            if len(risk_names) == 1 and risk_names[0] in self.risk_factors:
                exposure = self.risk_factors[risk_names[0]]
                # 检查是否为时间不变的风险因子
                has_date_index = isinstance(exposure.index, pd.DatetimeIndex)
                has_date_columns = isinstance(exposure.columns, pd.DatetimeIndex)
                if has_date_index or has_date_columns:
                    if date in exposure.columns:
                        groups = exposure.loc[assets, date]
                    else:
                        groups = exposure.loc[date, assets]
                else:
                    # 时间不变的风险因子，直接使用
                    if assets.isin(exposure.index).all():
                        groups = exposure.loc[assets]
                    elif assets.isin(exposure.columns).all():
                        groups = exposure.loc[:, assets]
                    else:
                        return factor_values
                    # 如果是 DataFrame，取第一列或转为 Series
                    if isinstance(groups, pd.DataFrame):
                        groups = groups.iloc[:, 0] if groups.shape[1] == 1 else groups.mean(axis=1)
                groups = groups.fillna("missing")
                return factor_values.groupby(groups).transform(
                    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
                )
            return factor_values

        return factor_values

    def neutralize_panel(
        self,
        factor_panel: pd.DataFrame,
        risk_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """对整个面板进行中性化。"""
        result = pd.DataFrame(index=factor_panel.index, columns=factor_panel.columns)
        for date in factor_panel.index:
            result.loc[date] = self.neutralize(
                factor_panel.loc[date].dropna(), date, risk_names
            )
        return result


# ─── 组合优化器基类 ──────────────────────────────────────────────────────────

class BasePortfolioOptimizer(ABC):
    """组合优化器基类。"""

    def __init__(
        self,
        risk_aversion: float = 1.0,
        max_weight: float = 0.1,
        min_weight: float = -0.1,
        turnover_penalty: float = 0.0,
        transaction_cost: float = 0.001,
    ):
        self.risk_aversion = risk_aversion
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.turnover_penalty = turnover_penalty
        self.transaction_cost = transaction_cost

    @abstractmethod
    def optimize(
        self,
        expected_returns: pd.Series,
        risk_model: RiskModel,
        prev_weights: pd.Series | None = None,
        constraints: dict | None = None,
    ) -> PortfolioResult:
        pass


# ─── ICIR 加权优化器 ─────────────────────────────────────────────────────────

class ICIRWeightOptimizer(BasePortfolioOptimizer):
    """ICIR 加权优化器。

    目标：最大化组合 ICIR
    w = argmax (w.T @ IC) / sqrt(w.T @ cov @ w)
    约束：风险预算、换手率、持仓限制
    """

    def __init__(
        self,
        risk_aversion: float = 1.0,
        max_weight: float = 0.05,
        min_weight: float = -0.05,
        turnover_penalty: float = 0.1,
        transaction_cost: float = 0.001,
        target_risk: float = 0.1,
        max_factor_exposure: float = 0.3,
    ):
        super().__init__(risk_aversion, max_weight, min_weight, 0, 0)
        self.target_risk = target_risk
        self.max_factor_exposure = max_factor_exposure
        self.turnover_penalty = turnover_penalty
        self.transaction_cost = transaction_cost

    def optimize(
        self,
        expected_returns: pd.Series,
        risk_model: RiskModel,
        prev_weights: pd.Series | None = None,
        constraints: dict | None = None,
    ) -> PortfolioResult:
        """优化组合权重。"""
        assets = expected_returns.index.intersection(risk_model.factor_exposure.index)
        n = len(assets)
        if n == 0:
            return PortfolioResult(
                weights=pd.Series(dtype=float),
                expected_return=0, expected_risk=0, sharpe_ratio=0,
                turnover=0, transaction_cost=0, net_sharpe=0,
                factor_exposure=pd.Series(dtype=float),
            )

        mu = expected_returns.loc[assets].values
        cov = risk_model.get_cov_matrix().loc[assets, assets].values
        B = risk_model.factor_exposure.loc[assets, risk_model.factor_names].values

        # 约束条件
        bounds = [(self.min_weight, self.max_weight)] * n

        # 线性约束：组合权重和为 1 (或 0 if market neutral)
        is_market_neutral = constraints.get("market_neutral", False) if constraints else False

        def objective(w):
            port_ret = w @ mu
            port_risk = np.sqrt(w @ cov @ w)
            if port_risk == 0:
                return -1e6

            sharpe = port_ret / port_risk

            # 换手率惩罚
            turnover = 0
            if prev_weights is not None:
                prev_aligned = prev_weights.reindex(assets).fillna(0).values
                turnover = np.sum(np.abs(w - prev_aligned))
                tc_cost = turnover * self.transaction_cost
            else:
                tc_cost = 0

            # 风险因子暴露惩罚
            factor_exp = B.T @ w
            exposure_penalty = np.sum(np.maximum(np.abs(factor_exp) - self.max_factor_exposure, 0) ** 2) * 100

            return -(sharpe - self.turnover_penalty * turnover - tc_cost - exposure_penalty)

        # 约束
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - (0 if is_market_neutral else 1)}]

        # 风险预算约束
        if constraints and "risk_budget" in constraints:
            rb = constraints["risk_budget"]
            if rb:
                def risk_budget_con(w):
                    mctr = (cov @ w) / np.sqrt(w @ cov @ w) if w @ cov @ w > 0 else np.ones(n)
                    return mctr * w - np.array([rb.get(a, 1/n) for a in assets])
                cons.append({"type": "eq", "fun": risk_budget_con})

        # 初始猜测
        if prev_weights is not None:
            w0 = prev_weights.reindex(assets).fillna(1/n).values
            w0 = np.clip(w0, self.min_weight, self.max_weight)
            w0 = w0 / w0.sum() if not is_market_neutral else w0 - w0.mean()
        else:
            w0 = np.ones(n) / n if not is_market_neutral else np.ones(n) / n - 1/n

        result = minimize(
            objective, w0, method="SLSQP",
            bounds=bounds, constraints=cons,
            options={"maxiter": 1000, "ftol": 1e-9}
        )

        if not result.success:
            warnings.warn(f"Optimization failed: {result.message}", stacklevel=2)

        weights = pd.Series(result.x, index=assets, name="weight")
        port_ret = weights @ mu
        port_risk = np.sqrt(weights @ cov @ weights)
        sharpe = port_ret / port_risk if port_risk > 0 else 0

        turnover = 0
        tc_cost = 0
        if prev_weights is not None:
            prev_aligned = prev_weights.reindex(assets).fillna(0)
            turnover = np.sum(np.abs(weights - prev_aligned))
            tc_cost = turnover * self.transaction_cost

        factor_exposure = pd.Series(B.T @ weights, index=risk_model.factor_names)

        return PortfolioResult(
            weights=weights,
            expected_return=port_ret,
            expected_risk=port_risk,
            sharpe_ratio=sharpe,
            turnover=turnover,
            transaction_cost=tc_cost,
            net_sharpe=sharpe - tc_cost / port_risk if port_risk > 0 else 0,
            factor_exposure=factor_exposure,
            metadata={"success": result.success, "message": result.message},
        )


# ─── 均值-方差优化器 ────────────────────────────────────────────────────────

class MeanVarianceOptimizer(BasePortfolioOptimizer):
    """经典均值-方差优化器。"""

    def optimize(
        self,
        expected_returns: pd.Series,
        risk_model: RiskModel,
        prev_weights: pd.Series | None = None,
        constraints: dict | None = None,
    ) -> PortfolioResult:
        assets = expected_returns.index.intersection(risk_model.factor_exposure.index)
        n = len(assets)
        if n == 0:
            return PortfolioResult(
                weights=pd.Series(dtype=float),
                expected_return=0, expected_risk=0, sharpe_ratio=0,
                turnover=0, transaction_cost=0, net_sharpe=0,
                factor_exposure=pd.Series(dtype=float),
            )

        mu = expected_returns.loc[assets].values
        cov = risk_model.get_cov_matrix().loc[assets, assets].values
        B = risk_model.factor_exposure.loc[assets, risk_model.factor_names].values

        is_market_neutral = constraints.get("market_neutral", False) if constraints else False

        # 目标：最大化 μ'w - 0.5 * λ * w'Σw
        def objective(w):
            ret = w @ mu
            risk = w @ cov @ w
            turnover_pen = 0
            if prev_weights is not None:
                prev_aligned = prev_weights.reindex(assets).fillna(0).values
                turnover = np.sum(np.abs(w - prev_aligned))
                turnover_pen = self.turnover_penalty * turnover
            return -(ret - 0.5 * self.risk_aversion * risk - turnover_pen)

        bounds = [(self.min_weight, self.max_weight)] * n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - (0 if is_market_neutral else 1)}]

        w0 = np.ones(n) / n if not is_market_neutral else np.ones(n) / n - 1/n

        result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)

        weights = pd.Series(result.x, index=assets, name="weight")
        port_ret = weights @ mu
        port_risk = np.sqrt(weights @ cov @ weights)
        sharpe = port_ret / port_risk if port_risk > 0 else 0

        turnover = 0
        tc_cost = 0
        if prev_weights is not None:
            prev_aligned = prev_weights.reindex(assets).fillna(0)
            turnover = np.sum(np.abs(weights - prev_aligned))
            tc_cost = turnover * self.transaction_cost

        factor_exposure = pd.Series(B.T @ weights, index=risk_model.factor_names)

        return PortfolioResult(
            weights=weights,
            expected_return=port_ret,
            expected_risk=port_risk,
            sharpe_ratio=sharpe,
            turnover=turnover,
            transaction_cost=tc_cost,
            net_sharpe=sharpe - tc_cost / port_risk if port_risk > 0 else 0,
            factor_exposure=factor_exposure,
            metadata={"success": result.success},
        )


# ─── 风险预算优化器 ────────────────────────────────────────────────────────

class RiskParityOptimizer(BasePortfolioOptimizer):
    """风险平价 / 风险预算优化器。"""

    def optimize(
        self,
        expected_returns: pd.Series,
        risk_model: RiskModel,
        prev_weights: pd.Series | None = None,
        constraints: dict | None = None,
    ) -> PortfolioResult:
        assets = expected_returns.index.intersection(risk_model.factor_exposure.index)
        n = len(assets)
        if n == 0:
            return PortfolioResult(
                weights=pd.Series(dtype=float),
                expected_return=0, expected_risk=0, sharpe_ratio=0,
                turnover=0, transaction_cost=0, net_sharpe=0,
                factor_exposure=pd.Series(dtype=float),
            )

        cov = risk_model.get_cov_matrix().loc[assets, assets].values
        B = risk_model.factor_exposure.loc[assets, risk_model.factor_names].values

        # 目标风险预算
        target_rb = constraints.get("risk_budget", None) if constraints else None
        if target_rb is None:
            target_rb = np.ones(n) / n
        else:
            target_rb = np.array([target_rb.get(a, 1/n) for a in assets])

        is_market_neutral = constraints.get("market_neutral", False) if constraints else False

        def objective(w):
            port_risk = np.sqrt(w @ cov @ w)
            if port_risk == 0:
                return 1e6
            mctr = (cov @ w) / port_risk
            rc = w * mctr  # 风险贡献
            return np.sum((rc - target_rb * port_risk) ** 2)

        bounds = [(self.min_weight, self.max_weight)] * n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - (0 if is_market_neutral else 1)}]

        w0 = np.ones(n) / n if not is_market_neutral else np.ones(n) / n - 1/n

        result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)

        weights = pd.Series(result.x, index=assets, name="weight")
        mu = expected_returns.loc[assets].values
        port_ret = weights @ mu
        port_risk = np.sqrt(weights @ cov @ weights)
        sharpe = port_ret / port_risk if port_risk > 0 else 0

        turnover = 0
        tc_cost = 0
        if prev_weights is not None:
            prev_aligned = prev_weights.reindex(assets).fillna(0)
            turnover = np.sum(np.abs(weights - prev_aligned))
            tc_cost = turnover * self.transaction_cost

        factor_exposure = pd.Series(B.T @ weights, index=risk_model.factor_names)

        return PortfolioResult(
            weights=weights,
            expected_return=port_ret,
            expected_risk=port_risk,
            sharpe_ratio=sharpe,
            turnover=turnover,
            transaction_cost=tc_cost,
            net_sharpe=sharpe - tc_cost / port_risk if port_risk > 0 else 0,
            factor_exposure=factor_exposure,
            metadata={"success": result.success, "risk_contribution": weights * (cov @ weights) / port_risk},
        )


# ─── 组合评估 ────────────────────────────────────────────────────────────────

class PortfolioEvaluator:
    """组合绩效评估器。"""

    @staticmethod
    def evaluate(
        weights: pd.Series,
        returns: pd.DataFrame,
        benchmark: pd.Series | None = None,
        risk_free: float = 0.0,
    ) -> dict[str, float]:
        """评估组合绩效。"""
        # 对齐
        common_assets = weights.index.intersection(returns.columns)
        weights = weights.loc[common_assets]
        returns = returns[common_assets]

        port_returns = (returns * weights).sum(axis=1)
        port_returns.name = "portfolio"

        metrics = {}

        # 总收益
        total_ret = (1 + port_returns).prod() - 1
        metrics["total_return"] = total_ret

        # 年化收益
        ann_ret = (1 + total_ret) ** (252 / len(port_returns)) - 1
        metrics["annualized_return"] = ann_ret

        # 年化波动
        ann_vol = port_returns.std() * np.sqrt(252)
        metrics["annualized_volatility"] = ann_vol

        # 夏普比率
        sharpe = (ann_ret - risk_free) / ann_vol if ann_vol > 0 else 0
        metrics["sharpe_ratio"] = sharpe

        # 最大回撤
        cum = (1 + port_returns).cumprod()
        roll_max = cum.expanding().max()
        drawdown = (cum - roll_max) / roll_max
        max_dd = drawdown.min()
        metrics["max_drawdown"] = max_dd

        # 卡玛比率
        calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0
        metrics["calmar_ratio"] = calmar

        # 胜率
        win_rate = (port_returns > 0).mean()
        metrics["win_rate"] = win_rate

        # 盈亏比
        avg_win = port_returns[port_returns > 0].mean() if (port_returns > 0).any() else 0
        avg_loss = port_returns[port_returns < 0].mean() if (port_returns < 0).any() else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf
        metrics["profit_factor"] = profit_factor

        # 基准相关
        if benchmark is not None:
            common_idx = port_returns.index.intersection(benchmark.index)
            pr = port_returns.loc[common_idx]
            bm = benchmark.loc[common_idx]
            excess = pr - bm
            metrics["excess_return"] = excess.mean() * 252
            metrics["information_ratio"] = excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0
            metrics["beta"] = pr.cov(bm) / bm.var() if bm.var() > 0 else 0
            metrics["alpha"] = pr.mean() * 252 - metrics["beta"] * bm.mean() * 252

        return metrics

    @staticmethod
    def factor_exposure_analysis(
        weights: pd.Series,
        risk_model: RiskModel,
    ) -> pd.Series:
        """分析组合因子暴露。"""
        assets = weights.index.intersection(risk_model.factor_exposure.index)
        weights_aligned = weights.reindex(assets).fillna(0)
        B = risk_model.factor_exposure.loc[assets, risk_model.factor_names]
        exposure = B.T @ weights_aligned
        return pd.Series(exposure, index=risk_model.factor_names)


# ─── 统一接口 ────────────────────────────────────────────────────────────────

def create_risk_model(
    factor_exposures: pd.DataFrame,
    factor_returns: pd.DataFrame,
    date: pd.Timestamp,
) -> RiskModel:
    """从因子暴露和因子收益创建风险模型。"""
    # 因子协方差
    factor_cov = factor_returns.cov()

    # 残差方差 (简化：假设特异风险为总方差减去因子解释方差)
    # 这里简化处理
    specific_risk = pd.Series(0.01, index=factor_exposures.index)

    return RiskModel(
        factor_names=list(factor_returns.columns),
        factor_cov=factor_cov,
        specific_risk=specific_risk,
        factor_exposure=factor_exposures,
        date=date,
    )


def run_portfolio_optimization(
    expected_returns: pd.Series,
    risk_model: RiskModel,
    optimizer_type: str = "icir",  # "icir", "mean_variance", "risk_parity"
    prev_weights: pd.Series | None = None,
    constraints: dict | None = None,
    **optimizer_kwargs,
) -> PortfolioResult:
    """统一组合优化接口。"""
    optimizers = {
        "icir": ICIRWeightOptimizer,
        "mean_variance": MeanVarianceOptimizer,
        "risk_parity": RiskParityOptimizer,
    }

    if optimizer_type not in optimizers:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    optimizer = optimizers[optimizer_type](**optimizer_kwargs)
    return optimizer.optimize(expected_returns, risk_model, prev_weights, constraints)


def evaluate_portfolio(
    weights: pd.Series,
    returns: pd.DataFrame,
    benchmark: pd.Series | None = None,
    risk_free: float = 0.0,
) -> dict[str, float]:
    """评估组合绩效。"""
    return PortfolioEvaluator.evaluate(weights, returns, benchmark, risk_free)


def get_factor_exposure(
    weights: pd.Series,
    risk_model: RiskModel,
) -> pd.Series:
    """获取组合因子暴露。"""
    return PortfolioEvaluator.factor_exposure_analysis(weights, risk_model)


__all__ = [
    # 数据结构
    "FactorData",
    "RiskModel",
    "PortfolioResult",
    # 分解
    "FactorDecomposer",
    # 中性化
    "RiskNeutralizer",
    # 优化器
    "BasePortfolioOptimizer",
    "ICIRWeightOptimizer",
    "MeanVarianceOptimizer",
    "RiskParityOptimizer",
    # 评估
    "PortfolioEvaluator",
    # 统一接口
    "create_risk_model",
    "run_portfolio_optimization",
    "evaluate_portfolio",
    "get_factor_exposure",
]
