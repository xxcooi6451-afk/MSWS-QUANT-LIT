"""把因子库（``quant.factors.basic_library``）当作裁判特征源。

abu 第 16 节给的第一条改进路径就是「编写更多裁判，寻找更多特征」。本模块让
已建成的因子库直接为 UMP 提供特征：把 K 线转成因子库需要的 panel，逐因子
算出序列，再按「区分好坏交易的能力」挑出前 K 个，避免特征维度爆炸。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from .dataset import TradeSample


def build_factor_panel(bars: Sequence[Mapping[str, Any]],
                       symbol: str = "SYM") -> dict[str, pd.DataFrame]:
    """把单标的 K 线转成因子库要求的 ``{列名: 宽表}``。"""
    from quant.exceptions import ConfigurationError

    rows: dict[str, list[float]] = {}
    dates: list[str] = []
    for bar in bars:
        dates.append(bar["date"])
        for column in ("open", "high", "low", "close", "volume"):
            value = bar.get(column)
            if value is not None:
                rows.setdefault(column, []).append(float(value))
            elif column in rows:
                rows[column].append(float("nan"))
    if "close" not in rows or not dates:
        raise ConfigurationError("bars 缺少 close 或为空，无法构建因子 panel")
    index = pd.Index(dates, name="date")
    panel: dict[str, pd.DataFrame] = {}
    for column, values in rows.items():
        if len(values) != len(dates):
            continue
        panel[column] = pd.DataFrame({symbol: values}, index=index)
    # amount 是常见因子的输入，缺失时用 close*volume 兜底
    if "amount" not in panel and "volume" in panel:
        panel["amount"] = panel["close"] * panel["volume"]
    return panel


def compute_factor_series(bars: Sequence[Mapping[str, Any]],
                          factor_ids: Sequence[str],
                          *, symbol: str = "SYM") -> dict[str, list[float]]:
    """逐因子算出序列；缺列或算不出的因子直接跳过（不阻断其它特征）。"""
    from quant.exceptions import ConfigurationError
    from quant.factors.basic_library import compute_library_factor

    panel = build_factor_panel(bars, symbol)
    series: dict[str, list[float]] = {}
    for factor_id in factor_ids:
        try:
            wide = compute_library_factor(factor_id, panel)
        except (ConfigurationError, KeyError, ValueError, TypeError):
            continue
        if wide is None or wide.empty or symbol not in wide.columns:
            continue
        series[factor_id] = [float(v) for v in wide[symbol].tolist()]
    return series


def build_factor_feature_table(
    bars_map: Mapping[str, Sequence[Mapping[str, Any]]],
    factor_ids: Sequence[str],
) -> dict[tuple[str, str], dict[str, float]]:
    """为每个 (sid, date) 产出因子特征（无法计算的因子自动忽略）。"""
    table: dict[tuple[str, str], dict[str, float]] = {}
    for sid, bars in bars_map.items():
        series = compute_factor_series(bars, factor_ids, symbol=str(sid))
        for index, bar in enumerate(bars):
            row: dict[str, float] = {}
            for factor_id, values in series.items():
                if index < len(values):
                    row[f"f_{factor_id}"] = values[index]
            table[(sid, bar["date"])] = row
    return table


def _discriminative_score(samples: Sequence[TradeSample],
                          name: str) -> float | None:
    """好/坏两组在该特征上的标准化均值差（越大越能区分）。"""
    good = [float(s.features[name]) for s in samples
            if s.label == 1 and name in s.features
            and not math.isnan(float(s.features[name]))]
    bad = [float(s.features[name]) for s in samples
           if s.label == 0 and name in s.features
           and not math.isnan(float(s.features[name]))]
    if len(good) < 2 or len(bad) < 2:
        return None
    mean_good = sum(good) / len(good)
    mean_bad = sum(bad) / len(bad)
    var_good = sum((v - mean_good) ** 2 for v in good) / len(good)
    var_bad = sum((v - mean_bad) ** 2 for v in bad) / len(bad)
    pooled = math.sqrt(var_good + var_bad)
    if pooled <= 1e-12:
        # 组内无方差：均值相同 → 无信息；均值不同 → 完美区分
        if abs(mean_good - mean_bad) <= 1e-12:
            return None
        return float("inf")
    return abs(mean_good - mean_bad) / pooled


def select_discriminative_factors(
    samples: Sequence[TradeSample], *, top_k: int = 12,
    prefix: str = "f_",
) -> list[str]:
    """按区分度挑出前 K 个因子特征（返回去掉前缀的因子 id）。"""
    if top_k < 1:
        from quant.exceptions import ConfigurationError

        raise ConfigurationError("top_k 必须 >= 1")
    names = sorted({
        name for sample in samples for name in sample.features
        if name.startswith(prefix)
    })
    scored = [
        (name, _discriminative_score(samples, name)) for name in names
    ]
    usable = [(name, score) for name, score in scored if score is not None]
    usable.sort(key=lambda item: item[1], reverse=True)
    return [name[len(prefix):] for name, _ in usable[:top_k]]


__all__ = [
    "build_factor_feature_table",
    "build_factor_panel",
    "compute_factor_series",
    "select_discriminative_factors",
]
