"""因子评价模块（纯库函数，零网络）。

以 日期->标的->值 的 dict 数据（FactorSeries）为输入，逐期横截面
计算 IC / rank_IC / ICIR / 分层收益 / 换手率 / 自相关，以及单因子、
多因子的整体评价报告。全部使用 numpy/pandas，无副作用。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from quant.common.errors import ConfigurationError
from quant.factors.composite import rank_ic as _composite_rank_ic

FactorSeries = dict[str, dict[str, float]]  # {date: {sid: value}}
RankSequence = list[dict[str, float]]       # 每期 {sid: 位置}


def _common_symbols(x: dict[str, float], r: dict[str, float]) -> list[str]:
    return [s for s in x if s in r]


def ic(xs: FactorSeries, rets: FactorSeries) -> list[float]:
    """逐期横截面 Pearson IC。

    公共日期为两侧交集；每期对共同标的值取 Pearson，<2 个标的或任一侧
    常数为零方差（分母为 0）的期跳过。返回各期 IC 列表。
    """
    out: list[float] = []
    for d in sorted(set(xs) & set(rets)):
        common = _common_symbols(xs[d], rets[d])
        if len(common) < 2:
            continue
        xv: np.ndarray = np.asarray([xs[d][s] for s in common], dtype=float)
        rv: np.ndarray = np.asarray([rets[d][s] for s in common], dtype=float)
        xc = xv - xv.mean()
        rc = rv - rv.mean()
        denom = np.sqrt(np.sum(xc ** 2) * np.sum(rc ** 2))
        if denom == 0:
            continue
        out.append(float(np.sum(xc * rc) / denom))
    return out


def rank_ic(xs: FactorSeries, rets: FactorSeries) -> list[float]:
    """逐期横截面秩相关（委托 composite.rank_ic）。

    与 ic 保持一致的跳过语义：<2 个标的的期跳过。
    """
    out: list[float] = []
    for d in sorted(set(xs) & set(rets)):
        common = _common_symbols(xs[d], rets[d])
        if len(common) < 2:
            continue
        out.append(float(_composite_rank_ic(xs[d], rets[d])))
    return out


def icir(ic_list: list[float]) -> float:
    """ICIR = mean / std；std<=0 或空序列回 0。"""
    if not ic_list:
        return 0.0
    arr: np.ndarray = np.asarray(ic_list, dtype=float)
    # Use sample std (ddof=1) to be consistent with ic_evaluator.py
    std = float(np.std(arr, ddof=1))
    if std <= 0:
        return 0.0
    return float(np.mean(arr) / std)


def ic_positive_ratio(ic_list: list[float]) -> float:
    """IC 为正的比例；空序列回 0。"""
    if not ic_list:
        return 0.0
    arr: np.ndarray = np.asarray(ic_list, dtype=float)
    return float(np.mean(arr > 0))


def grouped_returns(
    xs: FactorSeries,
    rets: FactorSeries,
    *,
    n_groups: int = 5,
) -> dict[str, Any]:
    """分层收益：每期按因子升序等分 n_groups 组取收益均值，跨期再平均。

    返回 {"means": {组序号: 平均收益}, "long_short": 最末组-首组, "n": n_groups}。
    n_groups<2 抛 ConfigurationError；空数据回零值。
    """
    if n_groups < 2:
        raise ConfigurationError(
            f"grouped_returns: n_groups 须 >=2，实际 {n_groups}")
    group_means: dict[int, list[float]] = {g: [] for g in range(n_groups)}
    for d in sorted(set(xs) & set(rets)):
        common = _common_symbols(xs[d], rets[d])
        if len(common) < n_groups:
            continue
        order = sorted(common, key=lambda s: xs[d][s])
        ordered_ret: np.ndarray = np.asarray([rets[d][s] for s in order], dtype=float)
        for g, part in enumerate(np.array_split(ordered_ret, n_groups)):
            group_means[g].append(float(np.mean(part)))
    if not group_means[0]:
        return {"means": {}, "long_short": 0.0, "n": n_groups}
    means = {g: float(np.mean(v)) for g, v in group_means.items() if v}
    long_short = means[max(means)] - means[min(means)]
    return {"means": means, "long_short": long_short, "n": n_groups}


def turnover(rank_seq: RankSequence) -> float:
    """相邻两期共同标的位置差绝对值均值；不足两期回 0。"""
    if len(rank_seq) < 2:
        return 0.0
    diffs: list[float] = []
    for r1, r2 in zip(rank_seq, rank_seq[1:], strict=False):
        common = sorted(set(r1) & set(r2))
        if not common:
            continue
        diffs.append(
            sum(abs(r1[s] - r2[s]) for s in common) / len(common))
    if not diffs:
        return 0.0
    return float(np.mean(diffs))


def autocorr(ts: list[float], lag: int = 1) -> float:
    """时序 Pearson 自相关（lag 阶滞后）；常数/空序列回 0。"""
    if lag <= 0:
        raise ValueError(f"autocorr: lag 须 >0，实际 {lag}")
    arr: np.ndarray = np.asarray(ts, dtype=float)
    n = len(arr)
    if n - lag < 2:
        return 0.0
    x = arr[:-lag]
    y = arr[lag:]
    xc = x - x.mean()
    yc = y - y.mean()
    denom = np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(xc * yc) / denom)


def evaluate_factor(xs: FactorSeries, rets: FactorSeries, *, n_groups: int = 5) -> dict[str, Any]:
    """单因子评价报告；空序列各量回 0。"""
    ic_list = ic(xs, rets)
    rk_list = rank_ic(xs, rets)
    observations = len(ic_list)
    if observations == 0:
        return {
            "ic_mean": 0.0,
            "ic": [],
            "rank_ic_mean": 0.0,
            "rank_ic": [],
            "icir": 0.0,
            "ic_positive_ratio": 0.0,
            "groups": {},
            "long_short": 0.0,
            "observations": 0,
        }
    groups = grouped_returns(xs, rets, n_groups=n_groups)
    return {
        "ic_mean": float(np.mean(ic_list)),
        "ic": ic_list,
        "rank_ic_mean": float(np.mean(rk_list)),
        "rank_ic": rk_list,
        "icir": icir(ic_list),
        "ic_positive_ratio": ic_positive_ratio(ic_list),
        "groups": groups["means"],
        "long_short": groups["long_short"],
        "observations": observations,
    }


def evaluate_many(
    library: dict[str, tuple[FactorSeries, FactorSeries]],
    *,
    n_groups: int = 5,
) -> list[dict[str, Any]]:
    """批量评价：先按 icir 降序、再按 long_short 降序，每项含 factor 键。"""
    rows: list[dict[str, Any]] = []
    for name, (xs, rets) in library.items():
        rep = evaluate_factor(xs, rets, n_groups=n_groups)
        rep["factor"] = name
        rows.append(rep)
    rows.sort(key=lambda r: (r["icir"], r["long_short"]), reverse=True)
    return rows
