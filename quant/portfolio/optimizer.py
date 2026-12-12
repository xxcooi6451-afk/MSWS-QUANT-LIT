"""Constrained mean-variance portfolio optimizer (plan 6.3).

Maximizes ``w·μ - λ/2·wᵀΣw`` net of a linear transaction-cost penalty
``cost_rate · Σ|w - w0|``, subject to:

* weights sum to 1 (long-only by default);
* per-name bounds ``[min_weight, max_weight]``;
* optional sector caps;
* optional turnover limit (L1).

The L1 cost/turnover terms are linearised with auxiliary variables so SLSQP
solves a smooth problem. Results are independently re-checked (see
``constraint_report``) instead of trusting the solver's exit message, and a
deterministic fallback (inverse-volatility or equal weight) is returned when
the problem is infeasible or SciPy is unavailable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class OptimizationConfig:
    """Tuning knobs for :func:`optimize_weights`."""

    risk_aversion: float = 2.0
    max_weight: float = 0.25
    min_weight: float = 0.0
    long_only: bool = True
    transaction_cost_bps: float = 10.0
    turnover_limit: float | None = None
    sector_caps: Mapping[str, float] = field(default_factory=dict)
    # Style-neutral constraints (plan 6.3): per-symbol factor loadings and the
    # max absolute net portfolio exposure allowed for each style.
    style_exposures: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    style_limits: Mapping[str, float] = field(default_factory=dict)
    fallback: str = "inverse_vol"  # "inverse_vol" | "equal"


@dataclass
class OptimizationResult:
    """Optimizer output with independent constraint verification."""

    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe: float
    turnover: float
    transaction_cost: float
    status: str
    message: str
    constraint_report: dict[str, bool] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return all(self.constraint_report.values()) if self.constraint_report else True

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "expected_return": round(self.expected_return, 6),
            "volatility": round(self.volatility, 6),
            "sharpe": round(self.sharpe, 6),
            "turnover": round(self.turnover, 6),
            "transaction_cost": round(self.transaction_cost, 6),
            "status": self.status,
            "message": self.message,
            "feasible": self.feasible,
            "constraint_report": dict(self.constraint_report),
        }


def _align_inputs(
    expected_returns: Mapping[str, float],
    covariance: pd.DataFrame,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    symbols = [str(s) for s in covariance.index]
    missing = [s for s in symbols if s not in expected_returns]
    if missing:
        raise ValueError(f"expected_returns missing symbols: {missing}")

    mu = np.array([float(expected_returns[s]) for s in symbols], dtype=float)
    sigma = np.asarray(covariance.loc[symbols, symbols].to_numpy(), dtype=float)
    sigma = (sigma + sigma.T) / 2.0
    # Tiny ridge keeps the problem strictly convex even with collinear assets.
    ridge = max(float(np.trace(sigma)) / max(len(symbols), 1) * 1e-8, 1e-12)
    sigma = sigma + np.eye(len(symbols)) * ridge
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError("expected_returns / covariance contain non-finite values")
    return symbols, mu, sigma


def _fallback_weights(
    symbols: list[str], sigma: np.ndarray, config: OptimizationConfig
) -> dict[str, float]:
    if config.fallback == "equal" or len(symbols) == 0:
        base = np.ones(len(symbols)) / max(len(symbols), 1)
    else:
        vols = np.sqrt(np.clip(np.diag(sigma), 1e-18, None))
        base = (1.0 / vols) / float((1.0 / vols).sum())
    base = np.clip(base, config.min_weight, config.max_weight)
    total = float(base.sum())
    base = np.ones(len(symbols)) / max(len(symbols), 1) if total <= 0 else base / total
    return {symbol: float(w) for symbol, w in zip(symbols, base, strict=False)}


def _portfolio_metrics(
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    previous: np.ndarray,
    cost_rate: float,
) -> tuple[float, float, float, float, float]:
    ret = float(weights @ mu)
    vol = float(np.sqrt(max(weights @ sigma @ weights, 0.0)))
    sharpe = ret / vol if vol > 0 else 0.0
    turnover = float(np.abs(weights - previous).sum())
    return ret, vol, sharpe, turnover, turnover * cost_rate


def _make_objective(
    n: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    cfg: OptimizationConfig,
    cost_rate: float,
) -> Callable[[np.ndarray], float]:
    def objective(x: np.ndarray) -> float:
        w, t = x[:n], x[n:]
        growth = float(w @ mu) - 0.5 * float(cfg.risk_aversion) * float(w @ sigma @ w)
        return -growth + cost_rate * float(t.sum())

    return objective


def _build_constraints(
    symbols: list[str],
    n: int,
    previous: np.ndarray,
    cfg: OptimizationConfig,
    sector_map: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    """Assemble the SLSQP constraint list (sum, L1 turn-over, sector, style)."""
    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda x: float(x[:n].sum()) - 1.0},
        {"type": "ineq", "fun": lambda x: x[n:] - (x[:n] - previous)},
        {"type": "ineq", "fun": lambda x: x[n:] - (previous - x[:n])},
    ]
    for sector, cap in dict(cfg.sector_caps).items():
        members = [
            index
            for index, symbol in enumerate(symbols)
            if sector_map is not None and sector_map.get(symbol) == sector
        ]
        if members:
            constraints.append(
                {
                    "type": "ineq",
                    "fun": (
                        lambda x, members=tuple(members), cap=float(cap): (
                            float(cap) - float(x[list(members)].sum())
                        )
                    ),
                }
            )
    if cfg.turnover_limit is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": (
                    lambda x, limit=float(cfg.turnover_limit): (
                        limit - float(x[n:].sum())
                    )
                ),
            }
        )
    for style, limit in dict(cfg.style_limits).items():
        loadings = np.array(
            [
                float(cfg.style_exposures.get(symbol, {}).get(style, 0.0))
                for symbol in symbols
            ],
            dtype=float,
        )
        cap = float(limit)
        # Two-sided: |w · loadings| <= cap.
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, loadings=loadings, cap=cap: (
                    cap - float(x[:n] @ loadings)
                ),
            }
        )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, loadings=loadings, cap=cap: (
                    cap + float(x[:n] @ loadings)
                ),
            }
        )
    return constraints


def _constraint_report(
    weights: dict[str, float],
    previous: Mapping[str, float],
    *,
    config: OptimizationConfig,
    sector_map: Mapping[str, str] | None,
) -> dict[str, bool]:
    total = sum(weights.values())
    bounds_ok = all(
        config.min_weight - 1e-9 <= w <= config.max_weight + 1e-9
        for w in weights.values()
    )
    turnover = sum(
        abs(weights.get(symbol, 0.0) - float(previous.get(symbol, 0.0)))
        for symbol in weights
    )
    sector_ok = True
    if sector_map:
        exposures: dict[str, float] = {}
        for symbol, weight in weights.items():
            sector = sector_map.get(symbol)
            if sector is None:
                continue
            exposures[sector] = exposures.get(sector, 0.0) + weight
        sector_ok = all(
            exposures.get(sector, 0.0) <= cap + 1e-6
            for sector, cap in dict(config.sector_caps).items()
        )
    turnover_ok = (
        config.turnover_limit is None or turnover <= float(config.turnover_limit) + 1e-6
    )
    report = {
        "sum_to_one": abs(total - 1.0) <= 1e-6,
        "bounds": bounds_ok,
        "sector_caps": sector_ok,
        "turnover_limit": turnover_ok,
        "long_only": (not config.long_only)
        or all(w >= -1e-9 for w in weights.values()),
    }
    # Only surface style keys when the caller asked for style neutrality, so the
    # default report shape is unchanged.
    for style, limit in dict(config.style_limits).items():
        exposure = _style_exposure(weights, config.style_exposures, style)
        report[f"style:{style}"] = abs(exposure) <= float(limit) + 1e-6
    return report


def _style_exposure(
    weights: Mapping[str, float],
    style_exposures: Mapping[str, Mapping[str, float]],
    style: str,
) -> float:
    """Net portfolio exposure to one style = Σ w_i · loading_i."""
    return float(
        sum(
            float(weight) * float(style_exposures.get(symbol, {}).get(style, 0.0))
            for symbol, weight in weights.items()
        )
    )


def _fallback_result(
    symbols: list[str],
    sigma: np.ndarray,
    mu: np.ndarray,
    previous: np.ndarray,
    cost_rate: float,
    cfg: OptimizationConfig,
    current_weights: Mapping[str, float],
    sector_map: Mapping[str, str] | None,
    message: str,
) -> OptimizationResult:
    weights = _fallback_weights(symbols, sigma, cfg)
    vector = np.array([weights[s] for s in symbols], dtype=float)
    ret, vol, sharpe, turnover, cost = _portfolio_metrics(
        vector, mu, sigma, previous, cost_rate
    )
    return OptimizationResult(
        weights=weights,
        expected_return=ret,
        volatility=vol,
        sharpe=sharpe,
        turnover=turnover,
        transaction_cost=cost,
        status="fallback",
        message=message,
        constraint_report=_constraint_report(
            weights, current_weights, config=cfg, sector_map=sector_map
        ),
    )


def _optimal_result(
    solution: Any,
    symbols: list[str],
    mu: Any,
    sigma: Any,
    previous: Any,
    cost_rate: float,
    current_weights: Mapping[str, float] | None,
    cfg: Any,
    sector_map: Mapping[str, str] | None,
) -> "OptimizationResult" | None:
    n = len(symbols)
    weights = {
        symbol: float(value)
        for symbol, value in zip(symbols, solution.x[:n], strict=False)
    }
    report = _constraint_report(
        weights, current_weights or {}, config=cfg, sector_map=sector_map
    )
    if not all(report.values()):
        return None
    ret, vol, sharpe, turnover, cost = _portfolio_metrics(
        solution.x[:n], mu, sigma, previous, cost_rate
    )
    return OptimizationResult(
        weights=weights,
        expected_return=ret,
        volatility=vol,
        sharpe=sharpe,
        turnover=turnover,
        transaction_cost=cost,
        status="optimal",
        message=str(getattr(solution, "message", "ok")),
        constraint_report=report,
    )


def optimize_weights(
    expected_returns: Mapping[str, float],
    covariance: "pd.DataFrame",
    *,
    config: OptimizationConfig | None = None,
    current_weights: Mapping[str, float] | None = None,
    sector_map: Mapping[str, str] | None = None,
) -> OptimizationResult:
    """Solve the constrained mean-variance problem for one portfolio."""
    cfg = config or OptimizationConfig()
    symbols, mu, sigma = _align_inputs(expected_returns, covariance)
    n = len(symbols)
    if n == 0:
        raise ValueError("covariance is empty")

    previous = np.array(
        [float((current_weights or {}).get(symbol, 0.0)) for symbol in symbols],
        dtype=float,
    )
    cost_rate = max(float(cfg.transaction_cost_bps), 0.0) / 10_000.0
    lower = max(cfg.min_weight, 0.0) if cfg.long_only else cfg.min_weight

    def _fallback(message: str) -> OptimizationResult:
        return _fallback_result(
            symbols,
            sigma,
            mu,
            previous,
            cost_rate,
            cfg,
            current_weights or {},
            sector_map,
            message,
        )

    if n * cfg.max_weight < 1.0 - 1e-9:
        return _fallback(
            f"infeasible bounds: {n} assets x max_weight {cfg.max_weight} < 1"
        )

    try:
        from scipy.optimize import minimize  # type: ignore[import-untyped]
    except Exception:  # pragma: no cover - scipy is a project dependency
        return _fallback("scipy unavailable; used deterministic fallback")

    # variables: [w_1..w_n, t_1..t_n] with t_i >= |w_i - w0_i|
    x0 = np.concatenate([np.full(n, 1.0 / n), np.abs(previous - 1.0 / n)])
    objective = _make_objective(n, mu, sigma, cfg, cost_rate)
    constraints = _build_constraints(symbols, n, previous, cfg, sector_map)
    bounds = [(lower, cfg.max_weight)] * n + [(0.0, 1.0)] * n
    solution = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    if not getattr(solution, "success", False):
        return _fallback(f"solver failed: {getattr(solution, 'message', 'unknown')}")

    result = _optimal_result(
        solution,
        symbols,
        mu,
        sigma,
        previous,
        cost_rate,
        current_weights or {},
        cfg,
        sector_map,
    )
    if result is None:
        return _fallback("solver result violated constraints; used fallback")
    return result


__all__ = ["OptimizationConfig", "OptimizationResult", "optimize_weights"]
