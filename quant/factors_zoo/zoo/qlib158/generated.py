"""Generated Qlib158 factors built from parameterized family templates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.factors_zoo.base import (
    delta,
    safe_div,
    ts_argmax,
    ts_argmin,
    ts_corr,
    ts_max,
    ts_mean,
    ts_min,
    ts_rank,
    ts_std,
)
from quant.factors_zoo.parametric import (
    FactorSpec,
    ParametricFactor,
    build_factor,
    parametric_factor,
)

Panel = dict[str, pd.DataFrame]
WindowOperator = Callable[[Panel, int], pd.DataFrame]
WINDOWS = (5, 10, 20, 30, 60)






@dataclass(frozen=True)
class _FamilyTemplate:
    operator: WindowOperator
    columns_required: tuple[str, ...]
    theme: tuple[str, ...]
    formula: str


def _beta(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(delta(close, window), close) / float(window)


def _counting_bars(panel: Panel, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = panel["close"]
    previous = close.shift(1)
    up = (close > previous).astype("float64")
    down = (close < previous).astype("float64")
    return (
        up.rolling(window=window, min_periods=window).mean(),
        down.rolling(window=window, min_periods=window).mean(),
    )


def _cntp(panel: Panel, window: int) -> pd.DataFrame:
    return _counting_bars(panel, window)[0]


def _cntn(panel: Panel, window: int) -> pd.DataFrame:
    return _counting_bars(panel, window)[1]


def _cntd(panel: Panel, window: int) -> pd.DataFrame:
    up_window, down_window = _counting_bars(panel, window)
    return up_window - down_window


def _corr(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    log_volume = np.log1p(panel["volume"])
    return ts_corr(close, log_volume, window)


def _cord(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    volume = panel["volume"]
    close_return = safe_div(close, close.shift(1))
    volume_return = safe_div(volume + 1.0, volume.shift(1) + 1.0)
    return ts_corr(close_return, np.log(volume_return), window)


def _imax(panel: Panel, window: int) -> pd.DataFrame:
    return ts_argmax(panel["high"], window) / float(window)


def _imin(panel: Panel, window: int) -> pd.DataFrame:
    return ts_argmin(panel["low"], window) / float(window)


def _imxd(panel: Panel, window: int) -> pd.DataFrame:
    return (
        ts_argmax(panel["high"], window) - ts_argmin(panel["low"], window)
    ) / float(window)


def _ma(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(ts_mean(close, window), close)


def _max(panel: Panel, window: int) -> pd.DataFrame:
    return safe_div(ts_max(panel["high"], window), panel["close"])


def _min(panel: Panel, window: int) -> pd.DataFrame:
    return safe_div(ts_min(panel["low"], window), panel["close"])


def _qtld(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    quantile = close.rolling(window=window, min_periods=window).quantile(0.2)
    return safe_div(quantile, close)


def _qtlu(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    quantile = close.rolling(window=window, min_periods=window).quantile(0.8)
    return safe_div(quantile, close)


def _rank(panel: Panel, window: int) -> pd.DataFrame:
    return ts_rank(panel["close"], window)


def _resi(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(close - ts_mean(close, window), close)


def _roc(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(close, close.shift(window)) - 1.0


def _rsqr(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    time = np.arange(len(close.index), dtype=np.float64)
    time_frame = pd.DataFrame(
        np.broadcast_to(time[:, None], close.shape).copy(),
        index=close.index,
        columns=close.columns,
    )
    correlation = ts_corr(close, time_frame, window)
    return correlation * correlation


def _rsv(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    highest = ts_max(panel["high"], window)
    lowest = ts_min(panel["low"], window)
    return safe_div(close - lowest, highest - lowest)


def _std(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(ts_std(close, window), close)


def _delta_parts(values: pd.DataFrame, window: int) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    difference = values - values.shift(1)
    positive = difference.where(difference > 0, 0.0)
    negative = (-difference).where(difference < 0, 0.0)
    absolute = difference.abs()
    roll = lambda frame: frame.rolling(window=window, min_periods=window).sum()  # noqa: E731
    return positive, negative, absolute, roll(absolute)


def _sump(panel: Panel, window: int) -> pd.DataFrame:
    positive, _, _, absolute_sum = _delta_parts(panel["close"], window)
    return safe_div(positive.rolling(window=window, min_periods=window).sum(), absolute_sum)


def _sumn(panel: Panel, window: int) -> pd.DataFrame:
    _, negative, _, absolute_sum = _delta_parts(panel["close"], window)
    return safe_div(negative.rolling(window=window, min_periods=window).sum(), absolute_sum)


def _sumd(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    positive, negative, _, absolute_sum = _delta_parts(close, window)
    positive_sum = positive.rolling(window=window, min_periods=window).sum()
    negative_sum = negative.rolling(window=window, min_periods=window).sum()
    return safe_div(positive_sum - negative_sum, absolute_sum)


def _vma(panel: Panel, window: int) -> pd.DataFrame:
    volume = panel["volume"]
    return safe_div(ts_mean(volume, window), volume + 1e-12)


def _vstd(panel: Panel, window: int) -> pd.DataFrame:
    volume = panel["volume"]
    return safe_div(ts_std(volume, window), volume + 1e-12)


def _vsump(panel: Panel, window: int) -> pd.DataFrame:
    positive, _, _, absolute_sum = _delta_parts(panel["volume"], window)
    return safe_div(positive.rolling(window=window, min_periods=window).sum(), absolute_sum)


def _vsumn(panel: Panel, window: int) -> pd.DataFrame:
    _, negative, _, absolute_sum = _delta_parts(panel["volume"], window)
    return safe_div(negative.rolling(window=window, min_periods=window).sum(), absolute_sum)


def _vsumd(panel: Panel, window: int) -> pd.DataFrame:
    volume = panel["volume"]
    positive, negative, _, absolute_sum = _delta_parts(volume, window)
    positive_sum = positive.rolling(window=window, min_periods=window).sum()
    negative_sum = negative.rolling(window=window, min_periods=window).sum()
    return safe_div(positive_sum - negative_sum, absolute_sum)


def _wvma(panel: Panel, window: int) -> pd.DataFrame:
    close = panel["close"]
    volume = panel["volume"]
    returns = safe_div(close, close.shift(1)) - 1.0
    return safe_div(ts_std(returns * volume, window), ts_mean(returns.abs() * volume, window))


_WINDOW_FAMILIES: dict[str, _FamilyTemplate] = {
    "BETA": _FamilyTemplate(_beta, ("close",), ("momentum",), r"\frac{\mathrm{close}_t-\mathrm{close}_{t-{window}}}{window\,\mathrm{close}}"),
    "CNTD": _FamilyTemplate(_cntd, ("close",), ("reversal",), r"\mathrm{CNTP}_{window}-\mathrm{CNTN}_{window}"),
    "CNTN": _FamilyTemplate(_cntn, ("close",), ("reversal",), r"\mathrm{rolling\_mean}(\mathrm{1}[\mathrm{close}<\mathrm{close}_{-1}],{window})"),
    "CNTP": _FamilyTemplate(_cntp, ("close",), ("reversal",), r"\mathrm{rolling\_mean}(\mathrm{1}[\mathrm{close}>\mathrm{close}_{-1}],{window})"),
    "CORD": _FamilyTemplate(_cord, ("close", "volume"), ("volume", "microstructure"), r"\mathrm{ts\_corr}(\mathrm{close}/\mathrm{close}_{-1},\log((\mathrm{volume}+1)/(\mathrm{volume}_{-1}+1)),{window})"),
    "CORR": _FamilyTemplate(_corr, ("close", "volume"), ("volume", "microstructure"), r"\mathrm{ts\_corr}(\mathrm{close},\log(\mathrm{volume}+1),{window})"),
    "IMAX": _FamilyTemplate(_imax, ("high",), ("momentum",), r"\mathrm{ts\_argmax}(\mathrm{high},{window})/{window}"),
    "IMIN": _FamilyTemplate(_imin, ("low",), ("momentum",), r"\mathrm{ts\_argmin}(\mathrm{low},{window})/{window}"),
    "IMXD": _FamilyTemplate(_imxd, ("high", "low"), ("momentum",), r"(\mathrm{ts\_argmax}(\mathrm{high},{window})-\mathrm{ts\_argmin}(\mathrm{low},{window}))/{window}"),
    "MA": _FamilyTemplate(_ma, ("close",), ("momentum",), r"\mathrm{ts\_mean}(\mathrm{close},{window})/\mathrm{close}"),
    "MAX": _FamilyTemplate(_max, ("high", "close"), ("momentum",), r"\mathrm{ts\_max}(\mathrm{high},{window})/\mathrm{close}"),
    "MIN": _FamilyTemplate(_min, ("low", "close"), ("momentum",), r"\mathrm{ts\_min}(\mathrm{low},{window})/\mathrm{close}"),
    "QTLD": _FamilyTemplate(_qtld, ("close",), ("momentum",), r"\mathrm{quantile}_{0.2}(\mathrm{close},{window})/\mathrm{close}"),
    "QTLU": _FamilyTemplate(_qtlu, ("close",), ("momentum",), r"\mathrm{quantile}_{0.8}(\mathrm{close},{window})/\mathrm{close}"),
    "RANK": _FamilyTemplate(_rank, ("close",), ("momentum",), r"\mathrm{ts\_rank}(\mathrm{close},{window})"),
    "RESI": _FamilyTemplate(_resi, ("close",), ("momentum",), r"(\mathrm{close}-\mathrm{ts\_mean}(\mathrm{close},{window}))/\mathrm{close}"),
    "ROC": _FamilyTemplate(_roc, ("close",), ("momentum",), r"\mathrm{close}_t/\mathrm{close}_{t-{window}}-1"),
    "RSQR": _FamilyTemplate(_rsqr, ("close",), ("momentum",), r"\mathrm{ts\_corr}(\mathrm{close},t,{window})^2"),
    "RSV": _FamilyTemplate(_rsv, ("high", "low", "close"), ("momentum",), r"(\mathrm{close}-\mathrm{ts\_min}(\mathrm{low},{window}))/(\mathrm{ts\_max}(\mathrm{high},{window})-\mathrm{ts\_min}(\mathrm{low},{window}))"),
    "STD": _FamilyTemplate(_std, ("close",), ("momentum",), r"\mathrm{ts\_std}(\mathrm{close},{window})/\mathrm{close}"),
    "SUMD": _FamilyTemplate(_sumd, ("close",), ("reversal",), r"\mathrm{SUMP}_{window}-\mathrm{SUMN}_{window}"),
    "SUMN": _FamilyTemplate(_sumn, ("close",), ("reversal",), r"\sum\max(-\Delta\mathrm{close},0)/\sum|\Delta\mathrm{close}|"),
    "SUMP": _FamilyTemplate(_sump, ("close",), ("reversal",), r"\sum\max(\Delta\mathrm{close},0)/\sum|\Delta\mathrm{close}|"),
    "VMA": _FamilyTemplate(_vma, ("volume",), ("volume", "volatility"), r"\mathrm{ts\_mean}(\mathrm{volume},{window})/\mathrm{volume}"),
    "VSTD": _FamilyTemplate(_vstd, ("volume",), ("volume", "volatility"), r"\mathrm{ts\_std}(\mathrm{volume},{window})/\mathrm{volume}"),
    "VSUMD": _FamilyTemplate(_vsumd, ("volume",), ("volume", "volatility"), r"\mathrm{VSUMP}_{window}-\mathrm{VSUMN}_{window}"),
    "VSUMN": _FamilyTemplate(_vsumn, ("volume",), ("volume", "volatility"), r"\sum\max(-\Delta v,0)/\sum|\Delta v|"),
    "VSUMP": _FamilyTemplate(_vsump, ("volume",), ("volume", "volatility"), r"\sum\max(\Delta v,0)/\sum|\Delta v|"),
    "WVMA": _FamilyTemplate(_wvma, ("close", "volume"), ("volume", "volatility"), r"\mathrm{ts\_std}(\mathrm{ret}\cdot v,{window})/\mathrm{ts\_mean}(|\mathrm{ret}|\cdot v,{window})"),
}


def _build_window_factors() -> dict[str, ParametricFactor]:
    factors: dict[str, ParametricFactor] = {}
    for family, template in _WINDOW_FAMILIES.items():
        for window in WINDOWS:
            factor = build_factor(
                FactorSpec(
                    family=family,
                    window=window,
                    description=f"Qlib158 {family}{window} factor",
                    operator=lambda panel, op=template.operator, n=window: op(panel, n),
                    columns_required=template.columns_required,
                    theme=template.theme,
                )
            )
            factor.metadata["formula_latex"] = template.formula.replace(
                "{window}", str(window)
            )
            factors[factor.factor_id] = factor
    return factors


KMID = parametric_factor(
    family="KMID",
    description="Qlib158 KMID factor",
    columns_required=("open", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["close"] - panel["open"], panel["open"]))

KLEN = parametric_factor(
    family="KLEN",
    description="Qlib158 KLEN factor",
    columns_required=("open", "high", "low"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["high"] - panel["low"], panel["open"]))

KUP = parametric_factor(
    family="KUP",
    description="Qlib158 KUP factor",
    columns_required=("open", "high", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["high"] - panel["open"].where(panel["open"] >= panel["close"], panel["close"]), panel["open"]))

KLOW = parametric_factor(
    family="KLOW",
    description="Qlib158 KLOW factor",
    columns_required=("open", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["open"].where(panel["open"] <= panel["close"], panel["close"]) - panel["low"], panel["open"]))

KSFT = parametric_factor(
    family="KSFT",
    description="Qlib158 KSFT factor",
    columns_required=("open", "high", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(2.0 * panel["close"] - panel["high"] - panel["low"], panel["open"]))

KMID2 = parametric_factor(
    family="KMID2",
    description="Qlib158 KMID2 factor",
    columns_required=("open", "high", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["close"] - panel["open"], panel["high"] - panel["low"]))

KUP2 = parametric_factor(
    family="KUP2",
    description="Qlib158 KUP2 factor",
    columns_required=("open", "high", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["high"] - panel["open"].where(panel["open"] >= panel["close"], panel["close"]), panel["high"] - panel["low"]))

KLOW2 = parametric_factor(
    family="KLOW2",
    description="Qlib158 KLOW2 factor",
    columns_required=("open", "high", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(panel["open"].where(panel["open"] <= panel["close"], panel["close"]) - panel["low"], panel["high"] - panel["low"]))

KSFT2 = parametric_factor(
    family="KSFT2",
    description="Qlib158 KSFT2 factor",
    columns_required=("open", "high", "low", "close"),
    theme=("microstructure",),
)(lambda panel: safe_div(2.0 * panel["close"] - panel["high"] - panel["low"], panel["high"] - panel["low"]))

_SHAPE_FORMULAS = {
    "KMID": r"(\mathrm{close}-\mathrm{open})/\mathrm{open}",
    "KLEN": r"(\mathrm{high}-\mathrm{low})/\mathrm{open}",
    "KUP": r"(\mathrm{high}-\max(\mathrm{open},\mathrm{close}))/\mathrm{open}",
    "KLOW": r"(\min(\mathrm{open},\mathrm{close})-\mathrm{low})/\mathrm{open}",
    "KSFT": r"(2\mathrm{close}-\mathrm{high}-\mathrm{low})/\mathrm{open}",
    "KMID2": r"(\mathrm{close}-\mathrm{open})/(\mathrm{high}-\mathrm{low})",
    "KUP2": r"(\mathrm{high}-\max(\mathrm{open},\mathrm{close}))/(\mathrm{high}-\mathrm{low})",
    "KLOW2": r"(\min(\mathrm{open},\mathrm{close})-\mathrm{low})/(\mathrm{high}-\mathrm{low})",
    "KSFT2": r"(2\mathrm{close}-\mathrm{high}-\mathrm{low})/(\mathrm{high}-\mathrm{low})",
}

for _factor in (KMID, KLEN, KUP, KLOW, KSFT, KMID2, KUP2, KLOW2, KSFT2):
    _factor.metadata["formula_latex"] = _SHAPE_FORMULAS[_factor.factor_id]

FACTORS: dict[str, ParametricFactor] = _build_window_factors()
FACTORS.update(
    {
        factor.factor_id: factor
        for factor in (KMID, KLEN, KUP, KLOW, KSFT, KMID2, KUP2, KLOW2, KSFT2)
    }
)

__all__ = ["FACTORS"]
