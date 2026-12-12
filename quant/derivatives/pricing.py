"""Black-Scholes pricing, Greeks, and implied-volatility solving.

Conventions:
  - ``S`` spot, ``K`` strike, ``T`` time to expiry (years), ``r`` risk-free
    rate (continuous), ``sigma`` annualized volatility.
  - ``option_type`` is ``"call"`` or ``"put"``.
  - Dividends are handled via a continuous ``q`` (default 0).

All functions are pure and vectorization-free for clarity/testability.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt

from scipy.stats import norm

from quant.exceptions import ConfigurationError


def _validate(S: float, K: float, T: float, sigma: float, opt: str) -> None:
    if S <= 0 or K <= 0:
        raise ConfigurationError("S and K must be positive")
    if T < 0:
        raise ConfigurationError("T must be >= 0")
    if sigma < 0:
        raise ConfigurationError("sigma must be >= 0")
    if opt not in ("call", "put"):
        raise ConfigurationError(f"option_type must be 'call' or 'put', got {opt!r}")


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    vol_t = sigma * sqrt(T)
    if vol_t == 0:
        return float("inf"), float("inf")
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_t
    d2 = d1 - vol_t
    return d1, d2


def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             option_type: str = "call", q: float = 0.0) -> float:
    """Black-Scholes-Merton price."""
    _validate(S, K, T, sigma, option_type)
    if T == 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    if sigma == 0:
        fwd = S * exp((r - q) * T)
        disc = exp(-r * T)
        return disc * (max(fwd - K, 0.0) if option_type == "call" else max(K - fwd, 0.0))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r = exp(-r * T)
    disc_q = exp(-q * T)
    if option_type == "call":
        return S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    return K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)


@dataclass(frozen=True)
class Greeks:
    """Option Greeks (per 1.0 change; theta per year, vega per 1.0 vol)."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call", q: float = 0.0) -> Greeks:
    """Black-Scholes Greeks."""
    _validate(S, K, T, sigma, option_type)
    if T == 0 or sigma == 0:
        # Degenerate: delta is a step, others ~0.
        if option_type == "call":
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if S < K else 0.0
        return Greeks(delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * sqrt(T))
    vega = S * disc_q * pdf_d1 * sqrt(T)

    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt(T))
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt(T))
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def implied_vol(price: float, S: float, K: float, T: float, r: float,
                option_type: str = "call", q: float = 0.0,
                tol: float = 1e-8, max_iter: int = 100) -> float:
    """Implied volatility via bisection (robust, arbitrage-bounded)."""
    if T <= 0:
        raise ConfigurationError("T must be > 0 for implied_vol")
    _validate(S, K, T, 1.0, option_type)
    intrinsic = max(S * exp(-q * T) - K * exp(-r * T), 0.0) if option_type == "call" \
        else max(K * exp(-r * T) - S * exp(-q * T), 0.0)
    if price < intrinsic - 1e-10:
        raise ConfigurationError("price below intrinsic value; no implied vol")

    lo, hi = 1e-6, 5.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        diff = bs_price(S, K, T, r, mid, option_type, q) - price
        if abs(diff) < tol:
            return mid
        if diff > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def put_call_parity_gap(call_price: float, put_price: float, S: float, K: float,
                        T: float, r: float, q: float = 0.0) -> float:
    """Arbitrage gap: ``C - P - (S e^{-qT} - K e^{-rT})`` (0 under parity)."""
    lhs = call_price - put_price
    rhs = S * exp(-q * T) - K * exp(-r * T)
    return lhs - rhs


__all__ = ["Greeks", "bs_price", "bs_greeks", "implied_vol", "put_call_parity_gap"]
