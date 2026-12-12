"""Cross-sectional diagnostics for mined factor candidates."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from quant.factors.stats.advanced import multiple_testing_correction, purged_kfold_cv


@dataclass(frozen=True)
class FactorDiagnostics:
    """Evaluation metrics used to rank and classify generated factors."""

    factor_name: str
    n_periods: int
    train_n_periods: int
    ic_mean: float
    ic_std: float
    icir: float
    t_stat: float
    coverage: float
    quantile_spread: float
    monotonicity: float
    turnover: float
    train_ic_mean: float
    train_icir: float
    validation_n_periods: int
    validation_ic_mean: float
    validation_icir: float
    validation_status: str
    composite_score: float

    # Multiple testing correction fields
    p_value: float = 0.0
    p_value_adjusted: float = 0.0
    mtc_method: str | None = None
    mtc_significant: bool = False

    def to_dict(self) -> dict[str, object]:
        return dict(asdict(self))


def _ic_series(
    factor: pd.DataFrame, forward_returns: pd.DataFrame
) -> pd.Series:
    common = factor.index.intersection(forward_returns.index)
    factor_values = factor.loc[common]
    forward_values = forward_returns.loc[common]
    if factor_values.empty:
        return pd.Series(dtype=float)

    valid_count = (~(factor_values.isna() | forward_values.isna())).sum(axis=1)
    correlation = factor_values.rank(axis=1).corrwith(
        forward_values.rank(axis=1), axis=1
    )
    return correlation.where(valid_count >= 3).dropna()


def _ic_statistics(ic: pd.Series) -> tuple[float, float, float, float]:
    if ic.empty:
        return 0.0, 0.0, 0.0, 0.0
    ic_mean = float(ic.mean())
    ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else 0.0
    if ic_std <= 1e-12:
        return ic_mean, ic_std, 0.0, 0.0
    icir = ic_mean / ic_std
    t_stat = ic_mean / (ic_std / np.sqrt(len(ic)))
    return ic_mean, ic_std, float(icir), float(t_stat)


def _coverage(
    factor: pd.DataFrame, forward_returns: pd.DataFrame
) -> float:
    common = factor.index.intersection(forward_returns.index)
    if common.empty:
        return 0.0
    factor_values = factor.loc[common]
    forward_values = forward_returns.loc[common]
    valid = ~(factor_values.isna() | forward_values.isna())
    total = factor_values.size
    return float(valid.sum().sum() / total) if total else 0.0


def _quantile_metrics(
    factor: pd.DataFrame, forward_returns: pd.DataFrame
) -> tuple[float, float]:
    common = factor.index.intersection(forward_returns.index)
    factor_values = factor.loc[common]
    forward_values = forward_returns.loc[common]
    if factor_values.empty:
        return 0.0, 0.0

    factor_array = factor_values.to_numpy(dtype=float)
    forward_array = forward_values.to_numpy(dtype=float)
    spreads: list[float] = []
    monotonic_values: list[float] = []
    group_indices: np.ndarray = np.arange(5, dtype=float)

    for row_index in range(len(factor_array)):
        factor_row = factor_array[row_index]
        forward_row = forward_array[row_index]
        valid = ~(np.isnan(factor_row) | np.isnan(forward_row))
        if int(valid.sum()) < 5:
            continue
        ordered_indices = np.argsort(factor_row[valid], kind="stable")
        groups = np.array_split(ordered_indices, 5)
        if any(len(group) == 0 for group in groups):
            continue
        valid_forward = forward_row[valid]
        means = np.asarray(
            [float(valid_forward[group].mean()) for group in groups]
        )
        spreads.append(float(means[-1] - means[0]))
        if np.std(means) <= 1e-12:
            monotonic_values.append(0.0)
        else:
            monotonic_values.append(float(np.corrcoef(group_indices, means)[0, 1]))

    if not spreads:
        return 0.0, 0.0
    spread = float(np.mean(spreads))
    return_scale = float(forward_values.stack().std(ddof=1))
    normalized_spread = spread / return_scale if return_scale > 1e-12 else 0.0
    monotonicity = float(np.mean(monotonic_values)) if monotonic_values else 0.0
    if not np.isfinite(monotonicity):
        monotonicity = 0.0
    return float(normalized_spread), monotonicity


def _turnover(factor: pd.DataFrame) -> float:
    if len(factor) < 2:
        return 0.0
    ranks = factor.rank(axis=1)
    differences = ranks.diff().abs().sum(axis=1)
    symbols = max(int(factor.notna().sum(axis=1).max()), 1)
    maximum = symbols * (symbols - 1)
    if maximum <= 0:
        return 0.0
    return float(differences.mean() / maximum)


def _validation_status(n_periods: int) -> str:
    if n_periods >= 20:
        return "ok"
    return "insufficient"


def _composite_score(
    *,
    validation_icir: float,
    spread: float,
    monotonicity: float,
    coverage: float,
    turnover: float,
    validation_n_periods: int,
    validation_status: str,
) -> float:
    if validation_n_periods == 0:
        return 0.0
    strength = min(abs(validation_icir), 2.0) / 2.0
    spread_score = min(abs(spread), 2.0) / 2.0
    monotonic_score = max(0.0, monotonicity)
    coverage_score = min(1.0, coverage)
    turnover_score = 1.0 - min(1.0, turnover)
    score = (
        40.0 * strength
        + 25.0 * spread_score
        + 20.0 * monotonic_score
        + 10.0 * coverage_score
        + 5.0 * turnover_score
    )
    if validation_status == "insufficient":
        score *= 0.8
    return round(float(score), 4)


def _ic_p_value(t_stat: float, n_periods: int) -> float:
    if n_periods <= 1:
        return 1.0
    df = n_periods - 1
    return float(2 * stats.t.sf(abs(t_stat), df))

def _compute_p_value_from_ic(ic):
    if len(ic) < 2:
        return 1.0
    ic_mean = float(ic.mean())
    ic_std = float(ic.std(ddof=1))
    if ic_std <= 1e-12:
        return 1.0
    t_stat = ic_mean / (ic_std / np.sqrt(len(ic)))
    return _ic_p_value(t_stat, len(ic))

def apply_multiple_testing_correction(diagnostics_list, method='holm', alpha=0.05):
    if not diagnostics_list:
        return diagnostics_list
    p_values = []
    for diag in diagnostics_list:
        if diag.t_stat != 0.0 and diag.n_periods > 1:
            p = _ic_p_value(diag.t_stat, diag.n_periods)
        else:
            p = 1.0
        p_values.append(p)
    import numpy as np

    adjusted = multiple_testing_correction(np.array(p_values), method=method, alpha=alpha)
    result = []
    for i, diag in enumerate(diagnostics_list):
        p_val = p_values[i]
        p_adj = float(adjusted[i])
        significant = p_adj < alpha
        from quant.factors.mining.diagnostics import FactorDiagnostics
        new_diag = FactorDiagnostics(
            factor_name=diag.factor_name,
            n_periods=diag.n_periods,
            train_n_periods=diag.train_n_periods,
            ic_mean=diag.ic_mean,
            ic_std=diag.ic_std,
            icir=diag.icir,
            t_stat=diag.t_stat,
            coverage=diag.coverage,
            quantile_spread=diag.quantile_spread,
            monotonicity=diag.monotonicity,
            turnover=diag.turnover,
            train_ic_mean=diag.train_ic_mean,
            train_icir=diag.train_icir,
            validation_n_periods=diag.validation_n_periods,
            validation_ic_mean=diag.validation_ic_mean,
            validation_icir=diag.validation_icir,
            validation_status=diag.validation_status,
            composite_score=diag.composite_score,
            p_value=p_val,
            p_value_adjusted=p_adj,
            mtc_method=method,
            mtc_significant=significant,
        )
        result.append(new_diag)
    return result


def evaluate_factor_diagnostics(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    factor_name: str = "generated_factor",
    validation_ratio: float = 0.3,
) -> FactorDiagnostics:
    """Evaluate one factor panel with IC, quantile, turnover, and validation metrics."""
    if not 0.1 <= validation_ratio <= 0.5:
        raise ValueError("validation_ratio must be between 0.1 and 0.5")
    if not isinstance(factor, pd.DataFrame) or not isinstance(forward_returns, pd.DataFrame):
        raise ValueError("factor and forward_returns must be DataFrames")

    common = factor.index.intersection(forward_returns.index)
    if len(common) < 5:
        raise ValueError("factor panel requires at least 5 periods")

    factor = factor.loc[common]
    forward_returns = forward_returns.loc[common]
    ic = _ic_series(factor, forward_returns)
    ic_mean, ic_std, icir, t_stat = _ic_statistics(ic)
    coverage = _coverage(factor, forward_returns)
    spread, monotonicity = _quantile_metrics(factor, forward_returns)
    turnover = _turnover(factor)

    split = max(1, int(len(common) * (1.0 - validation_ratio)))
    train_factor = factor.iloc[:split]
    train_returns = forward_returns.iloc[:split]
    train_ic = _ic_series(train_factor, train_returns)
    train_mean, _, train_icir, _ = _ic_statistics(train_ic)

    validation_factor = factor.iloc[split:]
    validation_returns = forward_returns.iloc[split:]
    validation_ic = _ic_series(validation_factor, validation_returns)
    validation_mean, _, validation_icir, _ = _ic_statistics(validation_ic)

    status = _validation_status(len(validation_ic))
    score = _composite_score(
        validation_icir=validation_icir,
        spread=spread,
        monotonicity=monotonicity,
        coverage=coverage,
        turnover=turnover,
        validation_n_periods=len(validation_ic),
        validation_status=status,
    )

    # Compute p-value from t-statistic
    p_value = _ic_p_value(t_stat, len(ic))

    return FactorDiagnostics(
        factor_name=factor_name,
        n_periods=int(len(ic)),
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        icir=round(icir, 6),
        t_stat=round(t_stat, 6),
        coverage=round(coverage, 6),
        quantile_spread=round(spread, 6),
        monotonicity=round(monotonicity, 6),
        turnover=round(turnover, 6),
        train_n_periods=int(len(train_ic)),
        train_ic_mean=round(train_mean, 6),
        train_icir=round(train_icir, 6),
        validation_n_periods=int(len(validation_ic)),
        validation_ic_mean=round(validation_mean, 6),
        validation_icir=round(validation_icir, 6),
        validation_status=status,
        composite_score=score,
        p_value=round(p_value, 6),
        p_value_adjusted=round(p_value, 6),  # Will be updated by MTC
        mtc_method=None,
        mtc_significant=False,
    )




def evaluate_factor_purged_cv(
    factor,
    forward_returns,
    factor_name='generated_factor',
    n_splits=5,
    embargo_pct=0.02,
    validation_ratio=0.2,
    purge_periods=0,
):
    common = factor.index.intersection(forward_returns.index)
    if len(common) < n_splits * 2:
        raise ValueError('Need at least {n_splits * 2} periods for {n_splits}-fold CV')
    factor = factor.loc[common]
    forward_returns = forward_returns.loc[common]
    n_samples = len(common)
    splits = purged_kfold_cv(n_samples=n_samples, n_splits=n_splits, embargo_pct=embargo_pct, shuffle=False)
    fold_results = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        if len(test_idx) == 0:
            continue
        if purge_periods:
            test_start = int(test_idx[0])
            test_end = int(test_idx[-1]) + 1
            train_idx = train_idx[
                (train_idx < test_start - purge_periods)
                | (train_idx >= test_end + purge_periods)
            ]
        train_factor = factor.iloc[train_idx]
        train_returns = forward_returns.iloc[train_idx]
        test_factor = factor.iloc[test_idx]
        test_returns = forward_returns.iloc[test_idx]
        train_ic = _ic_series(train_factor, train_returns)
        train_mean, _, train_icir, _ = _ic_statistics(train_ic)
        test_ic = _ic_series(test_factor, test_returns)
        test_mean, _, test_icir, _ = _ic_statistics(test_ic)
        fold_results.append({'fold': fold_idx, 'train_size': len(train_idx), 'test_size': len(test_idx), 'train_ic_mean': train_mean, 'train_icir': train_icir, 'test_ic_mean': test_mean, 'test_icir': test_icir})
    if fold_results:
        test_icirs = [f['test_icir'] for f in fold_results]
        test_means = [f['test_ic_mean'] for f in fold_results]
        import numpy as np
        mean_test_icir = float(np.mean(test_icirs))
        mean_test_ic = float(np.mean(test_means))
        std_test_icir = float(np.std(test_icirs, ddof=1)) if len(test_icirs) > 1 else 0.0
    else:
        mean_test_icir = mean_test_ic = std_test_icir = 0.0
    return {'factor_name': factor_name, 'n_splits': n_splits, 'embargo_pct': embargo_pct, 'purge_periods': int(purge_periods), 'mean_test_ic': mean_test_ic, 'mean_test_icir': mean_test_icir, 'std_test_icir': std_test_icir, 'fold_results': fold_results, 'overall_icir': mean_test_icir / std_test_icir if std_test_icir > 1e-12 else 0.0}

