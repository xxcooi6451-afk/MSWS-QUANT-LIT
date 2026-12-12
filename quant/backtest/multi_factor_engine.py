"""W6 端到端多因子归因 Pipeline（零网络依赖）。

封装完整流程：
  1. 合成因子收益（本地 fallback）或从 DataProvider 取因子
  2. 调用 MultiFactorAttributionEngine（纯函数，不改本体）
  3. Carino 平滑
  4. 返回 MultiFactorAttributionResult + 结构化摘要

网络不可用时自动走本地合成因子（market / size / value / momentum），
不修改 multi_factor_attribution.py 本体。
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import numpy as np

from quant.backtest.multi_factor_attribution import (
    MultiFactorAttributionEngine,
)
from quant.backtest.multi_factor_model import (
    FactorReturns,
    MultiFactorAttributionResult,
)
from quant.exceptions import ConfigurationError, DataError

log = logging.getLogger(__name__)

# ── 标准合成因子列表 ────────────────────────────────────────────────────────

SYNTHETIC_FACTORS: tuple[str, ...] = (
    "market",
    "size",
    "value",
    "momentum",
    "quality",
)


# ── 合成因子收益生成器 ──────────────────────────────────────────────────────

def _synthetic_factor_returns(
    start: str,
    end: str,
    factor_names: list[str] | None = None,
    seed: int = 42,
) -> FactorReturns:
    """生成确定性合成因子收益序列（用于无网络 fallback）。

    因子设计（每日独立正态噪声叠加）：
      market  : μ=0.0005, σ=0.012   （市场超额，日均 +5bp，σ=1.2%）
      size    : μ=0.0001, σ=0.008   （小市值溢价）
      value   : μ=0.0001, σ=0.007   （价值溢价）
      momentum: μ=0.0002, σ=0.010   （动量效应）
      quality : μ=0.0001, σ=0.006   （质量因子）

    无随机游走依赖（纯日频正态），保证回测可复现。

    Args:
        start: 开始日期 YYYY-MM-DD
        end:   结束日期 YYYY-MM-DD
        factor_names: 子集（None = 全部 SYNTHETIC_FACTORS）
        seed:  随机种子（默认 42，保证可复现）

    Returns:
        FactorReturns（日期严格升序、无重复）
    """
    rng = np.random.default_rng(seed)
    factors = list(factor_names) if factor_names else list(SYNTHETIC_FACTORS)

    # 生成交易日序列（跳过周末 + 硬编码节假日）
    from quant.data.provider import is_trading_day

    d = date.fromisoformat(start)
    e = date.fromisoformat(end)
    dates: list[str] = []
    current = d
    while current <= e:
        if is_trading_day(current.isoformat()):
            dates.append(current.isoformat())
        current += timedelta(days=1)

    if len(dates) < 10:
        raise DataError(f"日期区间 {start}~{end} 交易日不足 10 天")

    # 因子参数
    params = {
        "market":   (0.0005, 0.012),
        "size":    (0.0001, 0.008),
        "value":   (0.0001, 0.007),
        "momentum":(0.0002, 0.010),
        "quality": (0.0001, 0.006),
    }

    values: list[tuple[float, ...]] = []
    for _ds in dates:
        row = []
        for f in factors:
            mu, sigma = params.get(f, (0.0, 0.01))
            row.append(float(rng.normal(mu, sigma)))
        values.append(tuple(row))

    return FactorReturns(
        dates=tuple(dates),
        values=tuple(values),
        factor_names=tuple(factors),
    )


# ── 合成组合超额收益生成器 ──────────────────────────────────────────────────

def synthetic_portfolio_returns(
    start: str,
    end: str,
    factor_names: list[str] | None = None,
    beta_true: dict[str, float] | None = None,
    alpha: float = 0.0,
    noise_std: float = 0.005,
    seed: int = 99,
) -> tuple[dict[str, float], dict[str, float], FactorReturns]:
    """生成已知 ground-truth 的合成组合超额收益（用于测试）。

    模型：r_active_t = Σ_f β_f × r_f_t + α + ε_t

    Args:
        start: 开始日期
        end:   结束日期
        factor_names: 因子名列表（决定因子维度）
        beta_true: 真实 β 字典（None = 全部 0.5）
        alpha:  真实 alpha（日度）
        noise_std: 噪声标准差（残差 ε）
        seed:  随机种子

    Returns:
        (portfolio_returns, benchmark_returns, factor_returns)
        portfolio_returns: {date: r_portfolio}
        benchmark_returns: {date: 0.0}  （基准 = 0超额）
        factor_returns: FactorReturns
    """
    factors = list(factor_names) if factor_names else list(SYNTHETIC_FACTORS)
    if beta_true is None:
        beta_true = dict.fromkeys(factors, 0.5)

    fr = _synthetic_factor_returns(start, end, factors, seed=seed)
    rng = np.random.default_rng(seed + 1000)

    portfolio_returns: dict[str, float] = {}
    benchmark_returns: dict[str, float] = {}

    for ds, row in zip(fr.dates, fr.values, strict=False):
        r_active = alpha
        for f, r_f in zip(fr.factor_names, row, strict=False):
            r_active += beta_true.get(f, 0.0) * r_f
        # 添加噪声
        r_active += float(rng.normal(0.0, noise_std))
        portfolio_returns[ds] = r_active
        benchmark_returns[ds] = 0.0

    return portfolio_returns, benchmark_returns, fr


# ── 端到端 Pipeline ─────────────────────────────────────────────────────────

class MultiFactorAttributionPipeline:
    """多因子归因端到端 Pipeline。

    工作流：
      1. 初始化：确定日期范围 + 因子列表
      2. compute(): 自动从 DataProvider 拉因子收益（如不可用走合成 fallback）
                      → 调用 MultiFactorAttributionEngine
                      → 返回 MultiFactorAttributionResult
      3. summary():  返回结构化摘要 dict

    用法示例（无网络 fallback）：
      >>> pipe = MultiFactorAttributionPipeline(
      ...     factor_names=["market", "size", "value"],
      ...     start="2024-01-01",
      ...     end="2024-12-31",
      ... )
      >>> result = pipe.compute(portfolio_returns, benchmark_returns)
      >>> summary = pipe.summary()

    用法示例（有网络）：
      >>> from quant.data.provider import DataFeed, FeedConfig
      >>> feed = DataFeed()
      >>> pipe = MultiFactorAttributionPipeline(
      ...     factor_names=["mkt_excess", "smb", "hml"],
      ...     start="2024-01-01",
      ...     end="2024-12-31",
      ...     data_feed=feed,
      ... )
    """

    def __init__(
        self,
        factor_names: list[str],
        start: str,
        end: str,
        codes: list[str] | None = None,
        data_feed: Any = None,         # DataFeed | None
        use_carino: bool = True,
        rolling_window: int | None = None,
        synthetic_fallback: bool = True,
    ):
        """
        Args:
            factor_names: 关注的因子名列表
            start: 开始日期 YYYY-MM-DD
            end:   结束日期 YYYY-MM-DD
            codes: 涉及股票代码列表（用于因子暴露计算，None = 用合成）
            data_feed: DataFeed 实例（None = 纯本地合成）
            use_carino: 是否应用 Carino 平滑
            rolling_window: 滚动 β 窗口（None = 全样本）
            synthetic_fallback: 网络不可用时是否用合成数据（默认 True）
        """
        if not factor_names:
            raise ConfigurationError("factor_names 不能为空")
        self.factor_names = list(factor_names)
        self.start = start
        self.end = end
        self.codes = codes
        self.data_feed = data_feed
        self.use_carino = use_carino
        self.rolling_window = rolling_window
        self.synthetic_fallback = synthetic_fallback

        # 延迟初始化：因子收益在 compute() 时获取
        self._factor_returns: FactorReturns | None = None
        self._result: MultiFactorAttributionResult | None = None
        self._factor_data_source: str | None = None

    @property
    def factor_data_source(self) -> str | None:
        """返回因子收益来源：synthetic 或 feed。"""
        return self._factor_data_source

    # ── 数据获取（网络 / 本地合成）────────────────────────────────────────

    def _fetch_factor_returns(self) -> FactorReturns:
        """从 DataFeed 拉取因子收益，失败则走合成 fallback。"""
        if self.data_feed is None:
            self._factor_data_source = "synthetic"
            return self._synthetic_factors()

        try:
            # 尝试从 DataFeed 获取
            fr, complete_feed = self._fetch_from_feed()
            if fr is not None and len(fr.dates) >= 10:
                log.info("[mfa-pipeline] 使用 DataFeed 因子数据（%d 天）", len(fr.dates))
                self._factor_data_source = "feed" if complete_feed else "synthetic"
                return fr
        except Exception as exc:
            log.warning("[mfa-pipeline] DataFeed 获取失败: %s", exc)

        if not self.synthetic_fallback:
            raise RuntimeError(
                "DataFeed 不可用且 synthetic_fallback=False，无法获取因子收益"
            )

        log.warning("[mfa-pipeline] DataFeed 不可用，使用合成因子 fallback")
        self._factor_data_source = "synthetic"
        return self._synthetic_factors()

    def _fetch_from_feed(self) -> tuple[FactorReturns | None, bool]:
        """从 DataFeed 拉取 K 线并转换为因子收益。

        这里采用简化策略：从 DataFeed 拉取 codes[0] 的日 K 线，
        用其日收益率作为市场因子代理。
        完整实现可扩展为从外部因子库（如 tushare Fama-French 因子）拉取。

        Returns:
            (FactorReturns 或 None, 是否全部来自 feed)
        """
        if not self.codes:
            return None, False
        code = self.codes[0]
        from quant.data.provider import fetch_klines

        bars = fetch_klines(code, self.start, self.end, feed=self.data_feed)
        if not bars:
            return None, False

        # 构造市场超额因子：日收益率（基准 = 0）
        dates = [b["date"] for b in bars]
        close_prices = [b["close"] for b in bars]
        returns = []
        for i, c in enumerate(close_prices):
            if i == 0:
                returns.append(0.0)
            else:
                r = (c - close_prices[i - 1]) / close_prices[i - 1]
                returns.append(float(r))

        # 仅返回 market 因子（其他因子走合成）
        other_factors = [f for f in self.factor_names if f != "market"]
        if not other_factors:
            # 纯市场模型
            return FactorReturns(
                dates=tuple(dates),
                values=tuple((r,) for r in returns),
                factor_names=("market",),
            ), True

        # 混搭：market 用真实数据，剩余因子用合成
        synth = self._synthetic_factors()
        # 对齐合成因子的日期
        synth_by_date = dict(zip(synth.dates, synth.values, strict=False))
        synth_factors = list(synth.factor_names)

        values = []
        for ds, market_ret in zip(dates, returns, strict=False):
            row = [market_ret]
            for f in other_factors:
                if ds in synth_by_date:
                    idx = synth_factors.index(f) if f in synth_factors else 0
                    row.append(synth_by_date[ds][idx])
                else:
                    row.append(0.0)
            values.append(tuple(row))

        return FactorReturns(
            dates=tuple(dates),
            values=tuple(values),
            factor_names=tuple(["market"] + other_factors),
        ), False

    def _synthetic_factors(self) -> FactorReturns:
        """生成合成因子收益。"""
        return _synthetic_factor_returns(self.start, self.end, self.factor_names)

    # ── 核心 compute ─────────────────────────────────────────────────────

    def compute(
        self,
        portfolio_returns: dict[str, float],
        benchmark_returns: dict[str, float] | None = None,
        factor_returns: FactorReturns | None = None,
    ) -> MultiFactorAttributionResult:
        """计算多因子归因。

        Args:
            portfolio_returns: {date: r_portfolio}
            benchmark_returns: {date: r_benchmark}（None = 基准=0，所有超额=组合）
            factor_returns: 可选，预计算的因子收益（绕过内部合成，用于测试已知因子模型）

        Returns:
            MultiFactorAttributionResult

        Raises:
            ValueError: 数据不足
        """
        if benchmark_returns is None:
            benchmark_returns = dict.fromkeys(portfolio_returns, 0.0)

        # 1. 获取因子收益（优先使用外部注入，否则走内部合成）
        if factor_returns is not None:
            self._factor_returns = factor_returns
            self._factor_data_source = "feed"
        else:
            self._factor_returns = self._fetch_factor_returns()

        # 2. 对齐因子名（pipeline 指定的因子可能在因子收益中不存在）
        available = list(self._factor_returns.factor_names)
        requested = self.factor_names
        matched = [f for f in requested if f in available]

        if len(matched) < len(requested):
            set(requested) - set(available)
            raise ConfigurationError(
                f"请求的因子 {requested} 不在因子收益 {available} 中"
            )

        if not matched:
            raise ConfigurationError(
                f"请求的因子 {requested} 全部不在因子收益 {available} 中"
            )

        # 3. 调用纯函数引擎（不改 multi_factor_attribution.py 本体）
        result = MultiFactorAttributionEngine.compute(
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            factor_returns=self._factor_returns,
            factor_names=matched,
            rolling_window=self.rolling_window,
            use_carino=self.use_carino,
        )

        self._result = result
        return result

    # ── 结构化摘要 ───────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """返回结构化摘要。

        Returns:
            {
                "cumulative_alpha": float,        # 累计 alpha
                "top_factors": [                 # Top 3 因子（按累计贡献绝对值）
                    {"name": str, "contribution": float, "pct": float}
                ],
                "coverage": float,                # |sum_factor| / |active|（越接近 1 越好）
                "n_days": int,
                "start_date": str,
                "end_date": str,
                "factor_count": int,
                "total_active": float,
                "factor_total": float,
                "interpretation": str,            # 可读解读
            }
        """
        if self._result is None:
            raise RuntimeError("请先调用 compute()")
        r = self._result

        # 累计因子贡献（取绝对值排序）
        contribs = sorted(
            r.cumulative_factor_contrib.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )

        # Top 3
        total_abs = sum(abs(v) for v in r.cumulative_factor_contrib.values())
        top_factors = []
        for name, contrib in contribs[:3]:
            pct = abs(contrib) / total_abs if total_abs > 0 else 0.0
            top_factors.append({
                "name": name,
                "contribution": round(contrib, 6),
                "pct": round(pct, 4),
            })

        # 覆盖率
        factor_total = sum(r.cumulative_factor_contrib.values())
        active_total = r.cumulative_total_active
        if abs(active_total) > 1e-12:
            coverage = abs(factor_total) / abs(active_total)
        else:
            coverage = 1.0 if abs(factor_total) < 1e-12 else 0.0

        # 解读文本
        interp = self._interpret(r, top_factors, coverage)

        return {
            "cumulative_alpha": round(r.cumulative_alpha, 6),
            "top_factors": top_factors,
            "coverage": round(coverage, 4),
            "n_days": r.n_days,
            "start_date": r.start_date,
            "end_date": r.end_date,
            "factor_count": len(r.factor_names),
            "total_active": round(active_total, 6),
            "factor_total": round(factor_total, 6),
            "factor_data_source": self.factor_data_source,
            "interpretation": interp,
        }

    def _interpret(
        self,
        r: MultiFactorAttributionResult,
        top_factors: list[dict[str, Any]],
        coverage: float,
    ) -> str:
        """生成可读解读文本。"""
        parts = []

        # Alpha 方向
        if abs(r.cumulative_alpha) < 1e-9:
            alpha_desc = "组合无明显 alpha，整体超额收益由因子驱动。"
        elif r.cumulative_alpha > 0:
            alpha_desc = (
                f"组合存在正向 alpha（+{r.cumulative_alpha*100:.2f}%）"
                f"，体现选股能力。"
            )
        else:
            alpha_desc = (
                f"组合存在负向 alpha（{r.cumulative_alpha*100:.2f}%）"
                f"，选股能力偏弱。"
            )

        parts.append(alpha_desc)

        # Top 因子
        if top_factors:
            names = "、".join(f['name'] for f in top_factors)
            signs = []
            for f in top_factors:
                if r.cumulative_factor_contrib.get(f['name'], 0) > 0:
                    signs.append("正向贡献")
                else:
                    signs.append("负向拖累")
            parts.append(f"Top 因子：{names}，分别为" + "，".join(signs) + "。")

        # 覆盖率
        if coverage >= 0.95:
            parts.append(f"因子覆盖率 {coverage*100:.1f}% 很高，超额收益主要由因子解释。")
        elif coverage >= 0.7:
            parts.append(f"因子覆盖率 {coverage*100:.1f}% 良好，{r.cumulative_alpha*100:.2f}% 来自选股 alpha。")
        else:
            parts.append(
                f"因子覆盖率仅 {coverage*100:.1f}%，{r.cumulative_alpha*100:.2f}%"
                " 来自选股 alpha。"
            )

        return " ".join(parts)
