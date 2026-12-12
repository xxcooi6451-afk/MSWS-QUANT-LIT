"""B1-a：横截面因子预处理三件套 + 因子注册 schema（纯库函数，零网络）。

提供四块能力（均作用于单因子横截面 {sid: float}，缺值=缺键）：
  - winsorize    去极值（MAD 法）：median ± n·1.4826·MAD 裁剪；
  - neutralize   中性化（OLS 残差）：吸收风险暴露，可选组内中性化；
  - standardize  标准化（横截面 z-score，总体 std）；
  - FactorPrep / apply_recipes  声明式因子注册 schema，按名应用配方。

缺值语义沿用 screener 原则：不补值（防数据幻觉）。中性化保留 sid =
因子 ∩ 全部暴露集合；观测数不足报 ConfigurationError，不静默。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant.exceptions import ConfigurationError

FactorValues = dict[str, dict[str, float]]           # {factor: {sid: value}}
CrossSection = dict[str, float]                      # {sid: value}


def _as_array(xs: CrossSection, sids: list[str]) -> np.ndarray:
    return np.asarray([float(xs[s]) for s in sids], dtype=float)


def winsorize(xs: CrossSection, *, n: float = 5.0) -> CrossSection:
    """去极值（MAD 法）：把横截面值裁剪到 [median ± n·1.4826·MAD]。

    MAD=0（恒值/少点）→ 不裁剪，原样返回。保留全部 sid（只改值不增删键）。
    """
    values: np.ndarray = np.asarray([float(v) for v in xs.values()], dtype=float)
    if values.size == 0:
        return dict(xs)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= 0.0:
        return dict(xs)
    k = n * 1.4826 * mad
    lo, hi = median - k, median + k
    clipped = np.clip(values, lo, hi)
    return dict(zip(xs.keys(), (float(v) for v in clipped), strict=False))


def _ols_residual(xs: CrossSection, sids: list[str],
                  exposures: list[CrossSection]) -> dict[str, float]:
    """带截距 OLS 残差化；组内观测数不足 → ConfigurationError。"""
    y = _as_array(xs, sids)
    cols = [np.ones(len(sids))]
    cols.extend(
        np.asarray([float(e[s]) for s in sids], dtype=float)
        for e in exposures
    )
    x = np.column_stack(cols)
    if x.shape[0] < x.shape[1]:    # 观测数 < 参数数（欠定）才报错；恰定(n==k)允许
        raise ConfigurationError(
            f"neutralize 观测数({x.shape[0]})少于参数数({x.shape[1]})")
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ beta
    return dict(zip(sids, (float(v) for v in residual), strict=False))


def neutralize(xs: CrossSection, exposures: list[CrossSection],
               *, groups: dict[str, str] | None = None) -> CrossSection:
    """中性化（OLS 残差）：把因子值对风险暴露做横截面回归，取残差。

    exposures：若干风险向量（如 log 市值）。每个 exposure 只取在 xs 出现的 sid；
    保留 sid = 因子 sid ∩ (各 exposure 均存在的 sid)，缺暴露的 sid 剔除（不补值）。

    groups：{sid: 组}，给出时按组内分别 OLS 再重组（行业中性化）；
    exposures=[] 时退化为截距（组内/全局去均值）。任一组观测不足 → 报错。
    """
    if not xs:
        return {}
    sids: set[str] = set(xs)
    for e in exposures:
        sids &= set(e)
    sids_list: list[str] = sorted(sids)
    if not sids_list:
        return {}

    if groups is None:
        return _ols_residual(xs, sids_list, exposures) if len(sids_list) > 1 else {}

    result: CrossSection = {}
    by_group: dict[str, list[str]] = {}
    for s in sids_list:
        g = groups.get(s)
        if g is None:
            continue   # 无组归属的 sid 不在中性化结果中
        by_group.setdefault(g, []).append(s)
    for members in by_group.values():
        result.update(_ols_residual(xs, members, exposures))
    return result


def standardize(xs: CrossSection) -> CrossSection:
    """标准化（横截面 z-score，总体 std）。恒值或 n<2 → 全 0；空 → 空。"""
    if not xs:
        return {}
    sids = list(xs)
    values = _as_array(xs, sids)
    if values.size < 2 or np.all(values == values[0]):
        return dict.fromkeys(sids, 0.0)
    # Power-of-two scaling is exact in binary floating point. It preserves one
    # ULP differences while preventing overflow and subnormal underflow.
    scale = float(np.max(np.abs(values)))
    _, exponent = np.frexp(scale)
    scaled = np.ldexp(values, -int(exponent))
    centered = scaled - scaled[0]
    mean = float(np.mean(centered))
    std = float(np.std(centered))
    if std == 0.0:
        return dict.fromkeys(sids, 0.0)
    return {
        s: float((float(centered[i]) - mean) / std)
        for i, s in enumerate(sids)
    }


@dataclass(frozen=True)
class FactorPrep:
    """因子注册 schema：一项因子的声明式预处理配方。

    apply 依序执行 winsorize → neutralize → standardize（按开关）。缺值依赖
    neutralize 时须传入 exposures/groups，否则 ConfigurationError。
    """
    name: str
    winsorize: bool = True
    winsorize_n: float = 5.0
    neutralize: bool = False
    standardize: bool = True

    def apply(self, xs: CrossSection, *,
              exposures: list[CrossSection] | None = None,
              groups: dict[str, str] | None = None) -> CrossSection:
        out = xs
        if self.winsorize:
            out = winsorize(out, n=self.winsorize_n)
        if self.neutralize:
            if not exposures and not groups:
                raise ConfigurationError(
                    f"FactorPrep('{self.name}') 需传入 exposures 或 groups"
                    " 才能中性化")
            out = neutralize(out, exposures or [], groups=groups)
        if self.standardize:
            out = standardize(out)
        return out


def apply_recipes(factor_values: FactorValues,
                  recipes: dict[str, FactorPrep] | None = None, *,
                  exposures: list[CrossSection] | None = None,
                  groups: dict[str, str] | None = None,
                  default: FactorPrep | None = None) -> FactorValues:
    """按因子名批量应用注册配方；未登记的因子回落 default 配方。

    recipes=None 或某因子未登记时用 default（缺省 STANDARD_PREP）。
    exposures/groups 统一透传给需要中性化的配方。
    """
    fallback = default if default is not None else STANDARD_PREP
    recipes = recipes or {}
    out: FactorValues = {}
    for factor, xs in factor_values.items():
        prep = recipes.get(factor, fallback)
        out[factor] = prep.apply(xs, exposures=exposures, groups=groups)
    return out


# 默认配方：去极值 + 标准化（不中性化，需显式提供风险暴露）。
STANDARD_PREP = FactorPrep(name="standard")
