"""B2-c：因子挖掘搜索策略（纯库函数，零网络）。

提供：
- greedy_search：贪心搜索算子组合
- combine_factors：多因子权重组合
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from quant.factors.mining.ic_evaluator import ICReport, evaluate_factor

if TYPE_CHECKING:
    from quant.factors.mining.operators import OperatorSpec

# ─── 贪心搜索 ─────────────────────────────────────────────────────────────────

def _panel_data(panel: pd.DataFrame | dict) -> dict | None:
    """Normalize dict and wide-DataFrame inputs to operator inputs."""
    if isinstance(panel, dict):
        return panel or None
    if panel.empty:
        return None
    return panel.to_dict("series")


def _factor_series(factor_wide: pd.Series | pd.DataFrame) -> pd.Series:
    factor = (
        factor_wide.mean(axis=1)
        if isinstance(factor_wide, pd.DataFrame)
        else factor_wide
    )
    if factor.empty:
        raise ValueError("empty factor")
    return factor


def _aligned_factor(
    op: OperatorSpec,
    close: pd.Series | None,
    volume: pd.Series | None,
    index: pd.Index,
) -> pd.Series:
    factor = _factor_series(op.apply(close, volume))
    factor.name = op.name
    return factor.reindex(index)


def _evaluate_candidates(
    candidates: list[OperatorSpec],
    panel_data: dict,
    forward_returns: pd.DataFrame,
) -> dict[str, ICReport]:
    close = panel_data.get("close")
    volume = panel_data.get("volume")
    fwd_col = forward_returns.columns[0]
    reports: dict[str, ICReport] = {}

    for op in candidates:
        try:
            if op.need_volume and volume is None:
                continue
            factor = _aligned_factor(
                op, close, volume, forward_returns.index
            )
            fwd = forward_returns[fwd_col].reindex(forward_returns.index)
            reports[op.name] = evaluate_factor(factor, fwd)
        except Exception:
            continue
    return reports


def _is_too_correlated(
    op: OperatorSpec,
    selected_ops: list[OperatorSpec],
    close: pd.Series | None,
    volume: pd.Series | None,
    index: pd.Index,
    max_pair_corr: float,
) -> bool:
    try:
        new_factor = _aligned_factor(op, close, volume, index)
        for selected_op in selected_ops:
            selected_factor = _aligned_factor(
                selected_op, close, volume, index
            )
            corr = _rank_corr_series(new_factor, selected_factor)
            if abs(corr) >= max_pair_corr:
                return True
    except Exception:
        return True
    else:
        return False


def _select_factors(
    candidates: list[OperatorSpec],
    reports: dict[str, ICReport],
    panel_data: dict,
    forward_returns: pd.DataFrame,
    *,
    max_factors: int,
    min_icir: float,
    max_pair_corr: float,
) -> list[ICReport]:
    sorted_reports = sorted(reports.values(), key=lambda r: -abs(r.icir))
    selected: list[ICReport] = []
    selected_ops: list[OperatorSpec] = []
    close = panel_data.get("close")
    volume = panel_data.get("volume")

    for report in sorted_reports:
        if len(selected) >= max_factors:
            break
        if abs(report.icir) < min_icir:
            break
        op = next((c for c in candidates if c.name == report.factor_name), None)
        if op is None:
            continue
        if selected and max_pair_corr < 1.0 and _is_too_correlated(
            op, selected_ops, close, volume, forward_returns.index, max_pair_corr
        ):
            continue
        selected.append(report)
        selected_ops.append(op)
    return selected
def greedy_search(
    candidates: list[OperatorSpec],
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    max_factors: int = 10,
    min_icir: float = 0.3,
    max_pair_corr: float = 0.7,
) -> list[ICReport]:
    """贪心搜索因子组合。

    Parameters
    ----------
    candidates : list[OperatorSpec]
        候选算子列表。
    panel : pd.DataFrame
        宽表，index=日期，columns=sid，包含 'close' 和可选 'volume' 列。
        形状：(n_days, n_securities)。
    forward_returns : pd.DataFrame
        未来收益宽表，index=日期，columns=sid。
        forward_returns.loc[t] = panel['close'].pct_change(k).shift(-k)，
        即 t 时刻看到的未来 k 日收益。
    max_factors : int
        最多入选因子数。
    min_icir : float
        入选 ICIR 最低阈值（|ICIR| > min_icir 才考虑）。
    max_pair_corr : float
        入选因子间最大秩相关系数。

    Returns
    -------
    list[ICReport]
        入选因子的 ICReport 列表（按贪心选择顺序）。
    """
    panel_data = _panel_data(panel)
    if panel_data is None:
        return []

    reports = _evaluate_candidates(candidates, panel_data, forward_returns)
    if not reports:
        return []

    return _select_factors(
        candidates,
        reports,
        panel_data,
        forward_returns,
        max_factors=max_factors,
        min_icir=min_icir,
        max_pair_corr=max_pair_corr,
    )


def _rank_corr_series(a: pd.Series, b: pd.Series) -> float:
    """两序列的秩（Spearman）相关系数（标量版本）。"""
    valid = ~(a.isna() | b.isna())
    if valid.sum() < 3:
        return 0.0
    a_vals = a.loc[valid].values
    b_vals = b.loc[valid].values
    # 秩变换
    from scipy.stats import spearmanr
    corr, _ = spearmanr(a_vals, b_vals)
    return float(corr) if not np.isnan(corr) else 0.0


# ─── 因子组合 ──────────────────────────────────────────────────────────────────
def _equal_factor_weights(reports: list[ICReport]) -> dict[str, float]:
    weight = 1.0 / len(reports)
    return {report.factor_name: weight for report in reports}


def _absolute_icir_weights(reports: list[ICReport]) -> dict[str, float]:
    icir_absolute = {
        report.factor_name: abs(report.icir) for report in reports
    }
    total = sum(icir_absolute.values())
    if total <= 0:
        return _equal_factor_weights(reports)
    return {name: value / total for name, value in icir_absolute.items()}


def _signed_icir_weights(reports: list[ICReport]) -> dict[str, float]:
    icir_values = {report.factor_name: report.icir for report in reports}
    positive_total = sum(value for value in icir_values.values() if value > 0)
    negative_total = sum(abs(value) for value in icir_values.values() if value < 0)
    denominator = positive_total + negative_total
    weights: dict[str, float] = {}
    for name, value in icir_values.items():
        if value >= 0 and positive_total > 0 or value < 0 and negative_total > 0:
            weights[name] = value / denominator
        else:
            weights[name] = 0.0
    return weights


def combine_factors(
    reports: list[ICReport],
    weights: Literal["equal", "icir", "sign_icir"] = "icir",
) -> dict[str, float]:
    """多因子权重组合；返回 {factor_name: weight}。"""
    if not reports:
        return {}
    if weights == "equal":
        return _equal_factor_weights(reports)
    if weights == "icir":
        return _absolute_icir_weights(reports)
    if weights == "sign_icir":
        return _signed_icir_weights(reports)
    raise ValueError(
        f"combine_factors: unknown weights mode {weights!r}，"
        " 可选: 'equal', 'icir', 'sign_icir'"
    )


# ─── 报告生成 ──────────────────────────────────────────────────────────────────

def mining_summary(
    reports: list[ICReport],
    weights: dict[str, float] | None = None,
) -> str:
    """生成挖掘结果摘要报告。"""
    if not reports:
        return "无有效因子候选"

    lines = ["=" * 60, "因子挖掘摘要", "=" * 60]

    for i, r in enumerate(reports, 1):
        icir_sign = "+" if r.icir >= 0 else "-"
        lines.append(
            f"{i}. {r.factor_name}: "
            f"IC={r.ic_mean:.4f}, ICIR={icir_sign}{abs(r.icir):.4f}, "
            f"t={r.t_stat:.2f}, 评级={r.summary}"
        )
        if r.decay_ic:
            decay_str = ", ".join(f"lag{lag}={v:.3f}" for lag, v in r.decay_ic.items())
            lines.append(f"   IC衰减: {decay_str}")

    if weights:
        lines.append("-" * 60)
        lines.append("组合权重:")
        for name, w in weights.items():
            lines.append(f"  {name}: {w:.4f}")

    lines.append("=" * 60)
    return "\n".join(lines)
