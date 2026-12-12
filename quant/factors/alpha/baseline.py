"""Alpha factor baseline evaluation.

Builds an ICIR baseline report over the Alpha factor library using the
unified factor-mining evaluator plus cross-sectional preprocessing.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.factors.alpha import registry, validate_factors
from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig


def make_synthetic_panel(n_dates: int = 260, n_assets: int = 30, seed: int = 42) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Create a deterministic synthetic panel for baseline smoke runs."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:03d}" for i in range(n_assets)]

    returns = rng.normal(0.0, 0.01, size=(n_dates, n_assets))
    for i in range(1, n_dates):
        returns[i] += 0.10 * returns[i - 1]

    close = pd.DataFrame(100 + np.cumsum(returns, axis=0), index=dates, columns=symbols)
    panel: dict[str, pd.DataFrame] = {
        "close": close,
        "open": close * (1 + rng.normal(0.0, 0.002, size=close.shape)),
        "high": close * (1 + np.abs(rng.normal(0.0, 0.003, size=close.shape))),
        "low": close * (1 - np.abs(rng.normal(0.0, 0.003, size=close.shape))),
        "volume": pd.DataFrame(
            np.abs(rng.normal(1e6, 2e5, size=close.shape)), index=dates, columns=symbols
        ),
    }
    vwap = (panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4
    panel["vwap"] = vwap
    # 与 A 股 amount（千元）/ volume（手）的单位约定保持一致。
    panel["amount"] = vwap * panel["volume"] / 10.0
    # Forward return must be the NEXT period return so a factor built from
    # close up to date t genuinely predicts the following move.
    forward_returns = pd.DataFrame(returns, index=dates, columns=symbols).shift(-1)
    return panel, forward_returns


def _winsorize_row(row: pd.Series, n_std: float = 3.0) -> pd.Series:
    mu = row.mean()
    sd = row.std()
    if not np.isfinite(sd) or sd == 0:
        return row
    lo, hi = mu - n_std * sd, mu + n_std * sd
    return row.clip(lo, hi)


def _standardize_row(row: pd.Series) -> pd.Series:
    mu = row.mean()
    sd = row.std()
    if not np.isfinite(sd) or sd == 0:
        return row * 0.0
    return (row - mu) / sd


def cross_sectional_preprocess(
    factor_df: pd.DataFrame,
    method: str = "winsorize+standardize",
) -> pd.DataFrame:
    """Apply cross-sectional preprocessing per date."""
    steps = [s.strip().lower() for s in method.split("+")] if method else []
    out = factor_df.copy()

    if "winsorize" in steps:
        out = out.apply(_winsorize_row, axis=1)

    if "standardize" in steps:
        out = out.apply(_standardize_row, axis=1)

    return out


def _select_alpha_factors(
    version: str,
    implementation: str,
    factor_ids: list[str] | None,
    include_raw_inputs: bool,
) -> list[Any]:
    """Resolve the requested factors while preserving registry ordering."""
    if implementation not in {"templates", "classic"}:
        raise ValueError(f"未知因子实现类型: {implementation}")

    if implementation == "classic":
        from quant.factors.alpha.classic import get_classic_registry

        classic_registry = get_classic_registry()
        candidates: list[Any] = classic_registry.all(None if factor_ids else version)
        if not include_raw_inputs and not factor_ids:
            candidates = [factor for factor in candidates if not factor.is_raw_input]
    else:
        candidates = registry.all(version)

    if not factor_ids:
        return candidates

    by_id = {factor.id: factor for factor in candidates}
    missing = [factor_id for factor_id in factor_ids if factor_id not in by_id]
    if missing:
        raise KeyError(f"未知因子 id: {', '.join(missing)}")
    return [by_id[factor_id] for factor_id in factor_ids]


def _evaluate_alpha_factor(
    factor: Any,
    implementation: str,
    panel: dict[str, pd.DataFrame],
    evaluator: UnifiedEvaluator,
    preprocess: str,
    icir_clip: float,
) -> dict[str, Any]:
    """Evaluate one factor and retain the established success/error schema."""
    expression = factor.formula if implementation == "classic" else factor.expression
    lineage: dict[str, Any] = {
        "source": factor.source,
        "implementation": factor.implementation,
        "family": (
            factor.family if implementation == "classic" else "parametric_alpha"
        ),
        "is_proxy": factor.is_proxy,
        "is_raw_input": getattr(factor, "is_raw_input", False),
    }
    row: dict[str, Any] = {
        "id": factor.id,
        "category": factor.category.value,
        "expression": expression,
        "valid": factor.is_valid,
    }
    try:
        if implementation == "classic":
            factor_df = factor.compute(panel)
        else:
            factor_df = evaluator.evaluate_expression(expression)
        if preprocess:
            factor_df = cross_sectional_preprocess(factor_df, preprocess)
        evaluator._factor_cache[factor.id] = factor_df
        metrics = evaluator._evaluate_single_metric(factor.id, factor_df)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            **row,
            "icir": 0.0,
            "stability": 0.0,
            "decay": 0.0,
            "turnover": 1.0,
            "error": str(exc),
            **lineage,
        }

    icir = float(metrics.icir)
    if icir_clip and icir_clip > 0:
        icir = float(np.clip(icir, -icir_clip, icir_clip))
    return {
        **row,
        "icir": icir,
        "stability": float(metrics.stability),
        "decay": float(metrics.decay),
        "turnover": float(metrics.turnover),
        "error": metrics.error,
        **lineage,
    }


def evaluate_alpha_library(
    version: str = "191",
    implementation: str = "templates",
    factor_ids: list[str] | None = None,
    include_raw_inputs: bool = False,
    panel: dict[str, pd.DataFrame] | None = None,
    forward_returns: pd.DataFrame | None = None,
    n_jobs: int = 1,
    min_periods: int = 5,
    preprocess: str = "winsorize+standardize",
    icir_clip: float = 50.0,
) -> pd.DataFrame:
    """评估参数化模板或经典实现，并在结果中保留来源谱系。

    ``factor_ids`` 显式给出时可跨经典库选择；未给出时按 ``version`` 选择。
    经典 Qlib158 默认只评估 154 个信号，四个原始输入需显式开启。
    """
    if panel is None or forward_returns is None:
        panel, forward_returns = make_synthetic_panel()

    factors = _select_alpha_factors(
        version, implementation, factor_ids, include_raw_inputs
    )

    config = VectorizedConfig(n_jobs=n_jobs, use_cache=True, min_periods=min_periods)
    evaluator = UnifiedEvaluator(panel, forward_returns, config)

    rows = [
        _evaluate_alpha_factor(
            factor, implementation, panel, evaluator, preprocess, icir_clip
        )
        for factor in factors
    ]
    return pd.DataFrame(rows)


def summarize_baseline(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize a baseline report by category."""
    ok = df[df["error"].isna()] if "error" in df else df
    summary: dict[str, Any] = {
        "total": int(len(df)),
        "evaluated": int(len(ok)),
        "mean_icir": float(ok["icir"].mean()) if len(ok) else 0.0,
        "median_icir": float(ok["icir"].median()) if len(ok) else 0.0,
        "max_icir": float(ok["icir"].max()) if len(ok) else 0.0,
        "p90_abs_icir": float(ok["icir"].abs().quantile(0.90)) if len(ok) else 0.0,
        "by_category": {},
    }
    if "category" in ok.columns:
        for cat, grp in ok.groupby("category"):
            summary["by_category"][cat] = {
                "count": int(len(grp)),
                "mean_icir": float(grp["icir"].mean()),
                "max_icir": float(grp["icir"].max()),
            }
    return summary


def to_markdown(df: pd.DataFrame, summary: dict[str, Any], version: str = "191") -> str:
    """Render the baseline report as Markdown."""
    lines = []
    lines.append("# Alpha Factor Baseline Report")
    lines.append("")
    lines.append(f"- Version: {version}")
    lines.append(f"- Total factors: {summary['total']:d}")
    lines.append(f"- Evaluated: {summary['evaluated']:d}")
    lines.append(f"- Mean ICIR: {summary['mean_icir']:.4f}")
    lines.append(f"- Median ICIR: {summary['median_icir']:.4f}")
    lines.append(f"- Max ICIR: {summary['max_icir']:.4f}")
    lines.append(f"- P90 |ICIR|: {summary['p90_abs_icir']:.4f}")
    lines.append("")
    lines.append("## By Category")
    lines.append("")
    lines.append("| Category | Count | Mean ICIR | Max ICIR |")
    lines.append("| --- | --- | --- | --- |")
    for cat, info in sorted(summary["by_category"].items()):
        lines.append(
            f"| {cat} | {info['count']:d} | {info['mean_icir']:.4f} | "
            f"{info['max_icir']:.4f} |"
        )
    lines.append("")
    lines.append("## Top 20 by ICIR")
    lines.append("")
    lines.append("| ID | Category | ICIR | Stability | Expression |")
    lines.append("| --- | --- | --- | --- | --- |")
    top = df.sort_values("icir", ascending=False).head(20)
    for _, r in top.iterrows():
        lines.append(
            f"| {r['id']} | {r['category']} | {r['icir']:.4f} | "
            f"{r['stability']:.4f} | `{r['expression']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("Validating factor library ...")
    print(validate_factors("191"))

    print("Evaluating Alpha library baseline (synthetic panel) ...")
    df = evaluate_alpha_library(version="191", n_jobs=1)
    summary = summarize_baseline(df)
    print("Summary:", summary)
    print(to_markdown(df, summary))


if __name__ == "__main__":
    main()
