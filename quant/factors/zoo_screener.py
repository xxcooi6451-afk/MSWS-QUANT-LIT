"""批量因子计算适配：alpha zoo → 横截面因子值 → 既有 screener 链路（纯库函数，零网络）。

桥接两层：
- quant.factors.zoo_library.compute_alpha(alpha_id, panel) —— 单个 alpha 在 panel 上
  计算得宽表 DataFrame（index=date, columns=symbols），尊重 __alpha_meta__ 的
  min_warmup_bars 前导 NaN（上市/样本不足期自然缺值）。
- quant.factors.screener.rank_scores / targets_from_ranking —— 需要
  {factor: {sid: value}} 的横截面因子值形状。

本模块提供批量计算适配层：
- compute_factors(alpha_ids, panel, as_of=None) ->
    {alpha_id: {symbol: 末段有效值}}，供 rank_scores 直接消费。
- screen(alpha_ids, panel, prices, cash, top_n, ...) ->
    端到端：批量因子 → 横截面排名 → top-N 目标股数。

语义约定：
  - 每个 alpha、每个 symbol 只取「日期 <= as_of（缺省=末根 bar）的最后一格
    非 NaN 值」，从而跨标地对齐到同一决策日（PIT 视角），且天然排掉 warmup
    前导 NaN。
  - 无有效数据的 alpha / symbol 直接不放值；rank_scores 会对各因子取 sid 交集，
    缺失标的自动剔除（不补值，防数据幻觉）。
"""

from __future__ import annotations

import bisect
from typing import Any

import pandas as pd

from quant.backtest.performance import PerformanceEngine
from quant.exceptions import ConfigurationError
from quant.factors.preprocess import FactorPrep, apply_recipes
from quant.factors.screener import rank_scores, targets_from_ranking
from quant.factors.zoo_library import compute_alpha

FactorValues = dict[str, dict[str, float]]


def _cross_section(frame: pd.DataFrame | None, as_of: str | None) -> dict[str, float]:
    """从单个 alpha 宽表提取截至 as_of 的横截面有效值。

    Args:
        frame: 单 alpha 输出宽表（index=date, columns=symbols）。
        as_of: 决策日 YYYY-MM-DD；None 表示取最末一根 bar。

    Returns:
        {symbol: float}，仅含存在有效值的标的；每标的自 as_of 往前取最近
        一格非 NaN（尊重 warmup 前导 NaN，不补值）。
    """
    if frame is None or len(frame) == 0:
        return {}
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        frame = frame[frame.index <= cutoff]
        if frame.empty:
            return {}
    out: dict[str, float] = {}
    for col in frame.columns:
        vals = frame[col].dropna()
        if vals.empty:
            continue
        out[col] = float(vals.iloc[-1])
    return out


def compute_factors(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    *,
    as_of: str | None = None,
    prep: dict[str, FactorPrep] | None = None,
    exposures: list[dict[str, float]] | None = None,
    groups: dict[str, str] | None = None,
) -> FactorValues:
    """批量计算多个 alpha 在 panel 上、截至 as_of 的横截面因子值。

    Args:
        alpha_ids: 需要计算的 alpha id 列表（自动去重、保持入参顺序）。
        panel: {列名: 宽表}，index=date、columns=symbols（与 zoo compute 契约一致）。
        as_of: 决策日；None 表示取末根 bar。
        prep: 可选 {alpha_id: FactorPrep} 注册配方；缺省回落 STANDARD_PREP
            （未登记因子去极值+标准化、不中性化）。逐字透传给 apply_recipes。
        exposures: 可选风险暴露向量列表，供需要中性化的配方使用。
        groups: 可选 {sid: 组}，供组内中性化使用。

    Returns:
        {alpha_id: {symbol: float}}，为原始因子值经 apply_recipes 预处理后的结果；
        无有效数据的 alpha 不出现在结果中。
    """
    result: FactorValues = {}
    seen = set()
    for alpha_id in alpha_ids:
        if alpha_id in seen:
            continue
        seen.add(alpha_id)
        frame = compute_alpha(alpha_id, panel)
        cs = _cross_section(frame, as_of)
        if cs:
            result[alpha_id] = cs
    return apply_recipes(result, prep, exposures=exposures, groups=groups)  # type: ignore[no-any-return]


def screen(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    prices: dict[str, float],
    cash: float,
    *,
    top_n: int,
    lot_size: int = 100,
    weights: dict[str, float] | None = None,
    as_of: str | None = None,
    prep: dict[str, FactorPrep] | None = None,
    exposures: list[dict[str, float]] | None = None,
    groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """端到端批量筛选：批量因子计算（含预处理）→ rank_scores 排名 → targets。

    Args:
        alpha_ids: 参与打分的 alpha id 列表。
        panel: {列名: 宽表} 行情面板。
        prices: {symbol: 现价}，用于把排名转目标股数。
        cash: 可用资金。
        top_n: 买入标的上限。
        lot_size: 手/股整手口径，需能被整除。
        weights: 各 alpha 权重（缺省等权），透传 rank_scores。
        as_of: 决策日；None 表示取末根 bar。
        prep: 可选 {alpha_id: FactorPrep} 配方，透传 compute_factors；缺省 None
            由 compute_factors 回落 STANDARD_PREP（去极值+标准化、不中性化）。
        exposures: 中性化所需风险暴露（{symbol: 暴露} 列表），透传 compute_factors。
        groups: 中性化所需行业/分组（{symbol: group}），透传 compute_factors。

    Returns:
        {"factor_values": {alpha: {symbol: v}}（预处理后、用于打分的视图）,
         "ranked": [(symbol, score), ...] 降序,
         "targets": {symbol: 股数}}
    """
    factor_values = compute_factors(
        alpha_ids, panel, as_of=as_of, prep=prep, exposures=exposures, groups=groups
    )
    ranked = rank_scores(factor_values, weights=weights)
    targets = targets_from_ranking(ranked, prices, cash, top_n, lot_size=lot_size)
    return {
        "factor_values": factor_values,
        "ranked": ranked,
        "targets": targets,
    }


def _date_str(x: Any) -> str:
    """把 bar 日期（主为 DatetimeIndex 时间戳）格式化为 YYYY-MM-DD。"""
    return str(pd.Timestamp(x).strftime("%Y-%m-%d"))


def _panel_to_bars(panel: dict[str, pd.DataFrame]) -> tuple[dict[str, list[dict[str, float | str]]], list[str], list[pd.Timestamp]]:
    """把宽表行情面板转成 PortfolioEngine 的 {sid: [bar dict]} 对齐序列。

    - 取首列宽表的 index（日期）与 columns（标的）作为对齐基准，其余 column
      帧须与之一致（工程面板统一由 base 洗出同 index/columns）。
    - 每条 bar = {"date": ..., **{column_name: 该标的值}}，顺序按日期升序。
    """
    names = list(panel)
    if not names:
        raise ConfigurationError("panel 为空：无任何行情列")
    first = panel[names[0]]
    dates = list(first.index)
    symbols = list(first.columns)
    bars_map = {}
    for sym in symbols:
        rows = []
        for day in dates:
            row: dict[str, float | str] = {"date": _date_str(day)}
            for col in names:
                row[col] = float(panel[col].at[day, sym])
            rows.append(row)
        bars_map[sym] = rows
    return bars_map, symbols, dates


def _prices_as_of(
    panel: dict[str, pd.DataFrame], symbols: list[str], as_of: str
) -> dict[str, float]:
    """取各标的截至决策日 as_of 的收市价（末格非 NaN），用于该段定仓。"""
    closed = panel["close"]
    cutoff = pd.Timestamp(as_of)
    out: dict[str, float] = {}
    for sym in symbols:
        vals = closed[sym].dropna()
        vals = vals[vals.index <= cutoff]
        if len(vals):
            out[sym] = float(vals.iloc[-1])
    return out


def _cap_targets(
    targets: dict[str, int],
    prices: dict[str, float],
    cash: float,
    position_cap: float,
    lot_size: int,
) -> dict[str, int]:
    """按「单一持仓名义占比上限」收敛目标股数。

    每标的可分配名义 = cash × position_cap（全局封顶，不管 top_n 数量）；
    股数取 min(原目标, floor(封顶名义 / price / lot_size) × lot_size)。
    封顶后为 0 的标的直接从 targets 剔除（卖出，engine 侧 diff 命中回 0）。

    Args:
        position_cap: (0, 1] 内单标的资金占比上限。
    """
    cap_notional = cash * float(position_cap)
    out: dict[str, int] = {}
    for sid, shares in targets.items():
        px = prices.get(sid)
        if not px or px <= 0:
            continue
        cap_lots = int(cap_notional / px / lot_size) * lot_size
        q = min(int(shares), cap_lots)
        if q > 0:
            out[sid] = q
    return out


def _resolve_rebalance_dates(
    dates: list[Any],
    *,
    rebalance_every: int | None = None,
    rebalance_dates: list[str] | None = None,
) -> list[str]:
    """解析实际调仓决策日列表。

    - rebalance_dates 显式给定时优先采用（原样保留顺序）。
    - 否则 rebalance_every 每 N 根 bar 取一根作为决策日。
    - 两者皆无 → 空列表（调用方退化为单期末 bar 决策）。
    """
    if rebalance_dates is not None:
        return list(rebalance_dates)
    if rebalance_every is not None and rebalance_every >= 1:
        step = int(rebalance_every)
        return [_date_str(d) for d in dates[::step]]
    return []


def _segment_ranges(date_strs: list[str], decision_dates: list[str]) -> list[tuple[int, int]]:
    """把决策日映射到逐 bar 起点，切出互不重叠、覆盖到结尾的分段。

    Returns:
        [(start, end), ...] 每段覆盖 bars[start:end]；
        显式决策日不在 bar 序列内时按 bisect 就近取>= 的首根 bar，越界则空段。
    """
    n = len(date_strs)
    ranges = []
    for i, decision in enumerate(decision_dates):
        start = bisect.bisect_left(date_strs, decision)
        end = n
        if i + 1 < len(decision_dates):
            end = bisect.bisect_left(date_strs, decision_dates[i + 1])
        end = max(start, end)
        ranges.append((start, end))
    return ranges


def segmented_targets(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    cash: float,
    *,
    top_n: int,
    lot_size: int = 100,
    weights: dict[str, float] | None = None,
    rebalance_every: int | None = None,
    rebalance_dates: list[str] | None = None,
    prices: dict[str, float] | None = None,
    segment_cfgs: list[dict[str, Any]] | None = None,
    position_cap: float | None = None,
    as_of: str | None = None,
    prep: dict[str, FactorPrep] | None = None,
    exposures: list[dict[str, float]] | None = None,
    groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """生成定期调仓的逐 bar 目标股数和分段明细。

    每段决策日执行一次 ``screen``，段内目标保持常量；缺省价格取该决策日
    收盘价，``segment_cfgs`` 可逐段覆盖筛选配置。

    Args:
        position_cap: (0,1] 内单标的资金占比上限；None 表示不封顶。
        prep/exposures/groups: 预处理参数，逐段透传 screen()（prep 缺省 None 时
            由 compute_factors 回落 STANDARD_PREP，永不跳过——与 compute 契约一致）。

    Returns:
        {"target_vectors": {sid: [逐 bar 目标股数]}（对齐 bars、恒非负）,
         "segments": [{"date": 决策日, "single": {sid: 股数},
                       "factor_values": {...}, "ranked": [...]}]}
    """
    _validate_position_cap(position_cap)
    _, symbols, dates = _panel_to_bars(panel)
    date_strs = [_date_str(d) for d in dates]
    decision_dates = _segment_decision_dates(
        dates, date_strs, rebalance_every, rebalance_dates, as_of
    )
    ranges = _segment_ranges(date_strs, decision_dates)
    vectors = {sym: [0] * len(dates) for sym in symbols}
    segments = []

    for i, (decision, (start, end)) in enumerate(
        zip(decision_dates, ranges, strict=False)
    ):
        cfg = (
            segment_cfgs[i]
            if segment_cfgs is not None and i < len(segment_cfgs)
            else {}
        )
        eff_top_n, eff_weights, eff_prices, eff_prep = _segment_settings(
            cfg, top_n, weights, prices, prep
        )
        segment = _screen_segment(
            alpha_ids,
            panel,
            symbols,
            decision,
            cash,
            top_n=eff_top_n,
            lot_size=lot_size,
            weights=eff_weights,
            prices=eff_prices,
            prep=eff_prep,
            position_cap=position_cap,
            exposures=exposures,
            groups=groups,
        )
        segments.append(segment)
        _broadcast_segment_targets(vectors, symbols, segment["single"], start, end)
    return {"target_vectors": vectors, "segments": segments}


def _validate_position_cap(position_cap: float | None) -> None:
    """校验单标的资金占比上限。"""
    if position_cap is not None and not (0 < float(position_cap) <= 1):
        raise ConfigurationError(f"position_cap 必须在 (0, 1]：{position_cap!r}")


def _segment_decision_dates(
    dates: list[Any],
    date_strs: list[str],
    rebalance_every: int | None,
    rebalance_dates: list[str] | None,
    as_of: str | None,
) -> list[str]:
    """解析调仓日，并在无调度时保留末 bar/as_of 兜底。"""
    decisions = _resolve_rebalance_dates(
        dates, rebalance_every=rebalance_every, rebalance_dates=rebalance_dates
    )
    return decisions or [as_of or date_strs[-1]]


def _segment_settings(
    cfg: dict[str, Any],
    top_n: int,
    weights: dict[str, float] | None,
    prices: dict[str, float] | None,
    prep: dict[str, FactorPrep] | None,
) -> tuple[
    int, dict[str, float] | None, dict[str, float] | None, dict[str, FactorPrep] | None
]:
    """合并单段 override 与全局默认配置。"""
    eff_top_n = cfg.get("top_n", top_n)
    eff_weights = (
        cfg.get("weights", weights) if cfg.get("weights") is not None else weights
    )
    eff_prices = cfg.get("prices") if cfg.get("prices") is not None else prices
    eff_prep = cfg.get("prep", prep)
    return eff_top_n, eff_weights, eff_prices, eff_prep


def _screen_segment(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    symbols: list[str],
    decision: str,
    cash: float,
    *,
    top_n: int,
    lot_size: int,
    weights: dict[str, float] | None,
    prices: dict[str, float] | None,
    prep: dict[str, FactorPrep] | None,
    position_cap: float | None,
    exposures: list[dict[str, float]] | None,
    groups: dict[str, str] | None,
) -> dict[str, Any]:
    """执行单段选股、封顶并组装分段决策明细。"""
    px = prices if prices is not None else _prices_as_of(panel, symbols, decision)
    out = screen(
        alpha_ids,
        panel,
        px,
        cash,
        top_n=top_n,
        lot_size=lot_size,
        weights=weights,
        as_of=decision,
        prep=prep,
        exposures=exposures,
        groups=groups,
    )
    single = out["targets"]
    if position_cap is not None:
        single = _cap_targets(single, px, cash, position_cap, lot_size)
    return {
        "date": decision,
        "single": single,
        "factor_values": out["factor_values"],
        "ranked": out["ranked"],
    }


def _broadcast_segment_targets(
    vectors: dict[str, list[int]],
    symbols: list[str],
    single: dict[str, int],
    start: int,
    end: int,
) -> None:
    """把单段目标广播到段内逐 bar 向量，未选中标的归零。"""
    for sym in symbols:
        val = single.get(sym, 0)
        for b in range(start, end):
            vectors[sym][b] = val


def _metrics_to_dict(m: Any) -> dict[str, Any]:
    """把 PerformanceMetrics 转成可序列化 dict。m 为 None 时返回零占位。"""
    if m is None:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "days": 0,
            "final_value": 0.0,
        }
    return {
        "total_return": m.total_return,
        "annual_return": m.annual_return,
        "max_drawdown": m.max_drawdown,
        "sharpe": m.sharpe,
        "win_rate": m.win_rate,
        "days": m.days,
        "final_value": m.final_value,
    }


def segment_attribution(
    nav: list[dict[str, Any]],
    date_strs: list[str],
    decision_dates: list[str],
    cash: float,
    *,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """把全程 nav 按分段切片，逐段计算绩效归因。

    归因口径（telescope）：内段 final 取「下一决策日」前的持仓决定柱，末段取序列末
    值；配合 _segment_ranges 连续切分，各段 profit 相加严格等于全程净值增量，故
    Σ contribution_pct 精确逼近全程 total_return_pct（相对初始 cash 分母，仅受逐段
    round(2) 影响）。profit = 段末值 - 段首值；contribution_pct = profit / cash × 100。
    子区间指标复用 PerformanceEngine.compute 计算。nav 与 date_strs 逐 bar 对齐
    （nav[i] ↔ date_strs[i]）；segments 非空时为每段附 holdings/ranked（取对应
    segments[i]）。

    Args:
        nav: 全程净值 [{date, value}, ...]（升序、逐 bar）。
        date_strs: 逐 bar 日期 YYYY-MM-DD，与 nav 对齐。
        decision_dates: 每段决策日，与 segments 一致。
        cash: 初始资金（contribution 分母）。
        segments: 可选分段决策明细，用于附 holdings / ranked。

    Returns:
        {"cash": float, "total_return_pct": float,
         "segments": [ {date/range/days/nav/return_pct/profit/contribution_pct/
                        metrics/holdings/ranked} ],
         "best": {"date", "return_pct"} | None,
         "worst": {"date", "return_pct"} | None}

    Notes:
        - 归因失败/数据不足时返回零结构，不抛异常（错误隔离）。
        - 单段 len<2 → 该段指标零占位（PerformanceEngine 同口径）。
    """
    if len(nav) < 2:
        return _empty_attribution(cash)

    ranges = _segment_ranges(date_strs, decision_dates)
    segs = []
    for i, (decision, (start, end)) in enumerate(
        zip(decision_dates, ranges, strict=False)
    ):
        detail = segments[i] if segments is not None and i < len(segments) else None
        segs.append(_segment_attribution_item(nav, decision, start, end, cash, detail))
    return _attribution_result(cash, nav, segs)


def _empty_attribution(cash: float) -> dict[str, Any]:
    """数据不足时返回稳定的零归因结构。"""
    return {
        "cash": float(cash),
        "total_return_pct": 0.0,
        "segments": [],
        "best": None,
        "worst": None,
    }


def _segment_attribution_item(
    nav: list[dict[str, Any]],
    decision: str,
    start: int,
    end: int,
    cash: float,
    detail: dict[str, Any] | None,
) -> dict[str, Any]:
    """裁剪单段区间并组装该段归因明细。"""
    start = min(start, len(nav) - 1)
    end = min(max(end, start + 1), len(nav))
    # 内段 final 取下一决策日前收市值；末段取序列末值，保证 telescope 可加。
    effective = nav[start : min(end, len(nav) - 1) + 1]
    v0 = effective[0]["value"]
    v1 = effective[-1]["value"]
    metrics, ret, profit = _segment_performance(effective, v0, v1)
    item: dict[str, Any] = {
        "date": decision,
        "range": [start, end],
        "days": len(effective),
        "nav": {"start": v0, "end": v1},
        "return_pct": round(ret, 2),
        "profit": round(profit, 2),
        "contribution_pct": round(profit / cash * 100, 2) if cash else 0.0,
        "metrics": metrics,
    }
    _attach_segment_details(item, detail)
    return item


def _segment_performance(
    effective: list[dict[str, Any]], v0: Any, v1: Any
) -> tuple[dict[str, Any], float, float]:
    """按既有口径计算单段指标、收益率与损益。"""
    if len(effective) < 2:
        return _metrics_to_dict(None), 0.0, 0.0
    metrics = _metrics_to_dict(PerformanceEngine.compute(effective))
    ret = (v1 / v0 - 1) * 100 if v0 else 0.0
    profit = v1 - v0
    return metrics, ret, profit


def _attach_segment_details(
    item: dict[str, Any], detail: dict[str, Any] | None
) -> None:
    """把分段决策明细附加到归因项。"""
    if detail is None:
        return
    item["holdings"] = detail["single"]
    item["ranked"] = detail["ranked"]


def _attribution_result(
    cash: float, nav: list[dict[str, Any]], segs: list[dict[str, Any]]
) -> dict[str, Any]:
    """组装全程收益、分段明细与 best/worst 汇总。"""
    total0 = nav[0]["value"]
    total1 = nav[-1]["value"]
    total_return = (total1 / total0 - 1) * 100 if total0 else 0.0
    best, worst = _best_worst(segs)
    return {
        "cash": float(cash),
        "total_return_pct": round(total_return, 2),
        "segments": segs,
        "best": best,
        "worst": worst,
    }


def _rebuild_bar_shares(
    date_strs: list[str],
    trades: list[dict[str, Any]]
) -> dict[str, list[float]]:
    """按成交重建逐 bar（收盘时点）持仓股数：buy 累加、sell 扣减。trades 仅含实际成交，成交日不在 date_strs 则忽略；返回 {sid: [逐 bar 股数]} 按 date_strs 对齐。当 bar 语义：成交于成交 date 所在 bar 的股数上立即生效（引擎先撮合后算 nav，trade.date=反映 bar），无需推迟一根。"""
    sids = sorted({t["security_id"] for t in trades})
    idx = {d: i for i, d in enumerate(date_strs)}
    events: list[list[dict[str, Any]]] = [[] for _ in date_strs]
    for t in sorted(trades, key=lambda x: (x["date"], x["security_id"])):
        i = idx.get(t["date"])
        if i is not None:
            events[i].append(t)
    run = dict.fromkeys(sids, 0.0)
    shares = {sid: [0.0] * len(date_strs) for sid in sids}
    for i in range(len(date_strs)):
        for t in events[i]:
            sid = t["security_id"]
            run[sid] += t["qty"] if t["side"] == "buy" else -t["qty"]
        for sid in sids:
            shares[sid][i] = run[sid]
    return shares


_RESIDUAL_NO_TRADES = "no_trades"
_RESIDUAL_UNALLOC = "fees_cash_timing_unallocated"
_RESIDUAL_MISSING_MV = "unallocated_mv"


def _close_map(
    trades: list[dict[str, Any]],
    close: dict[str, pd.Series] | None
) -> dict[str, list[float] | None]:
    """把 close 序列转 per-sid 列表；缺 close / 全 NaN 记 None。"""
    out = {}
    for sid in sorted({t["security_id"] for t in trades}):
        series = close.get(sid) if close else None
        if series is None:
            out[sid] = None
            continue
        vals = [None if pd.isna(x) else float(x) for x in series]
        out[sid] = vals if any(v is not None for v in vals) else None
    return out


def _segment_window(
    nav: list[dict[str, Any]],
    start: int,
    end: int
) -> tuple[int, int, int, list[float]]:
    """Clamp a decision-date window to the available NAV bars."""
    start = min(start, len(nav) - 1)
    end = min(max(end, start + 1), len(nav))
    final_idx = min(end, len(nav) - 1)
    values = [float(item["value"]) for item in nav[start : final_idx + 1]]
    return start, end, final_idx, values


def _segment_return_summary(
    values: list[float],
    cash: float
) -> tuple[float, float]:
    first, last = values[0], values[-1]
    days = len(values)
    seg_return = round((last / first - 1) * 100, 2) if first and days >= 2 else 0.0
    profit = last - first if days >= 2 else 0.0
    contribution = round(profit / cash * 100, 2) if cash else 0.0
    return seg_return, contribution


def _short_holding_segment(
    decision: str,
    start: int,
    end: int,
    values: list[float],
    seg_return: float,
    contribution: float,
    no_trades: bool
) -> dict[str, Any]:
    label = _RESIDUAL_NO_TRADES if no_trades else _RESIDUAL_UNALLOC
    return {
        "date": decision,
        "range": [start, end],
        "days": len(values),
        "total_return_pct": seg_return,
        "contribution_pct": contribution,
        "holdings": [],
        "residual": {"label": label, "contribution_pct": contribution},
    }


def _has_complete_close(
    close_series: list[float] | None,
    start: int,
    final_idx: int
) -> bool:
    return close_series is not None and all(
        close_series[index] is not None for index in range(start, final_idx + 1)
    )


def _average_weight_and_contribution(
    share_series: list[float],
    close_series: list[float],
    nav_values: list[float],
    start: int,
    final_idx: int
) -> tuple[float, float]:
    weights = []
    contribution = 0.0
    for index in range(start, final_idx + 1):
        nav_value = nav_values[index - start]
        weight = (
            share_series[index] * close_series[index] / nav_value if nav_value else 0.0
        )
        weights.append(weight)
        if index > start and close_series[index - 1]:
            previous_mv = share_series[index - 1] * close_series[index - 1]
            price_return = close_series[index] / close_series[index - 1] - 1
            contribution += previous_mv * price_return
    average_weight = sum(weights) / len(weights) if weights else 0.0
    return average_weight, contribution


def _holding_record(
    sid: str,
    share_series: list[float],
    close_series: list[float],
    nav_values: list[float],
    cash: float,
    start: int,
    final_idx: int
) -> dict[str, Any]:
    average_weight, contribution = _average_weight_and_contribution(
        share_series, close_series, nav_values, start, final_idx
    )
    return_pct = (
        round((close_series[final_idx] / close_series[start] - 1) * 100, 2)
        if close_series[start]
        else 0.0
    )
    contribution_pct = round(contribution / cash * 100, 2) if cash else 0.0
    return {
        "security_id": sid,
        "mv_start": round(share_series[start] * close_series[start], 2),
        "mv_end": round(share_series[final_idx] * close_series[final_idx], 2),
        "avg_weight": round(average_weight, 4),
        "return_pct": return_pct,
        "contribution_pct": contribution_pct,
    }


def _holding_records(
    shares: dict[str, list[float]],
    close_map: dict[str, list[float] | None],
    nav_values: list[float],
    cash: float,
    start: int,
    final_idx: int
) -> tuple[list[dict[str, Any]], bool, float]:
    holdings = []
    missing_close = False
    contribution_total = 0.0
    for sid in shares:
        close_series = close_map.get(sid)
        if not _has_complete_close(close_series, start, final_idx):
            missing_close = True
            continue
        holding = _holding_record(
            sid, shares[sid], close_series, nav_values, cash, start, final_idx
        )
        holdings.append(holding)
        contribution_total += holding["contribution_pct"]
    holdings.sort(key=lambda holding: abs(holding["contribution_pct"]), reverse=True)
    return holdings, missing_close, contribution_total


def _holding_segment(
    decision: str,
    raw_start: int,
    raw_end: int,
    nav: list[dict[str, Any]],
    shares: dict[str, list[float]],
    close_map: dict[str, list[float] | None],
    cash: float,
    no_trades: bool
) -> dict[str, Any]:
    start, end, final_idx, values = _segment_window(nav, raw_start, raw_end)
    seg_return, contribution = _segment_return_summary(values, cash)
    if len(values) < 2:
        return _short_holding_segment(
            decision, start, end, values, seg_return, contribution, no_trades
        )

    holdings, missing_close, holding_contribution = _holding_records(
        shares, close_map, values, cash, start, final_idx
    )
    label = (
        _RESIDUAL_NO_TRADES
        if no_trades
        else (_RESIDUAL_MISSING_MV if missing_close else _RESIDUAL_UNALLOC)
    )
    return {
        "date": decision,
        "range": [start, end],
        "days": len(values),
        "total_return_pct": seg_return,
        "contribution_pct": contribution,
        "holdings": holdings,
        "residual": {
            "label": label,
            "contribution_pct": round(contribution - holding_contribution, 2),
        },
    }


def _holding_segments(
    nav: list[dict[str, Any]],
    date_strs: list[str],
    decision_dates: list[str],
    cash: float,
    trades: list[dict[str, Any]],
    close: dict[str, pd.Series] | None
) -> list[dict[str, Any]]:
    """逐段持仓资金贡献归因核心（错误已隔离）。"""
    close_map = _close_map(trades, close)
    shares = _rebuild_bar_shares(date_strs, trades)
    ranges = _segment_ranges(date_strs, decision_dates)
    no_trades = not trades
    return [
        _holding_segment(decision, start, end, nav, shares, close_map, cash, no_trades)
        for decision, (start, end) in zip(decision_dates, ranges, strict=False)
    ]


def _best_worst(segs: list[dict[str, Any]], rkey: str = "return_pct") -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not segs:
        return None, None
    best = max(segs, key=lambda s: s[rkey])
    worst = min(segs, key=lambda s: s[rkey])
    return (
        {"date": best["date"], "return_pct": best[rkey]},
        {"date": worst["date"], "return_pct": worst[rkey]},
    )


def holding_attribution(nav, date_strs, decision_dates, cash, trades, *, close=None):
    """把全程成交按分段归因到具体持仓标的（资金贡献）。

    纯新增，不触碰引擎。逐段口径（range/最终柱）与 segment_attribution 复用
    _segment_ranges + telescope：每段 Σ holdings.contribution_pct + residual
    == contribution_pct（round(2) 浮点容差 1e-6 内精确闭合，residual 兜底
    费用/现金/T+1 时点/舍入/缺失价）。

    Returns:
        {"cash": float, "segments": [ {date/range/days/total_return_pct/
          contribution_pct/holdings/residual} ], "best"/"worst"|None}
    """
    if len(nav) < 2 or not decision_dates:
        return {"cash": float(cash), "segments": [], "best": None, "worst": None}
    try:
        segs = _holding_segments(nav, date_strs, decision_dates, cash, trades, close)
    except Exception:
        return {"cash": float(cash), "segments": [], "best": None, "worst": None}
    best, worst = _best_worst(segs, "total_return_pct")
    return {"cash": float(cash), "segments": segs, "best": best, "worst": worst}


def _drive_engine(
    bars_map: dict[str, list[dict]],
    dates: list[Any],
    target_vectors: dict[str, list[int]],
    cash: float,
    *,
    fee_rate: float,
    slippage_rate: float,
    timing: str,
    delay_bars: int,
    max_wait_bars: int,
    max_order_value_pct: float,
    max_position_pct: float,
    random_seed: int | None,
    run_id: str,
):
    """共享引擎运行：构建 BacktestContext 并喂 PortfolioEngine.run（对齐校验统一走引擎）。

    Returns:
        PortfolioEngine.run 的原始结果。
    """
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import (
        CostPolicy,
        ExecutionPolicy,
        default_price_limit_policy,
    )
    from quant.portfolio.engine import PortfolioEngine

    context = BacktestContext(
        run_id=run_id,
        strategy_id="alpha_screen",
        strategy_version="1.0.0",
        snapshot_id=run_id,
        universe_id="alpha_screen",
        universe_version="UNKNOWN",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date=_date_str(dates[0]),
        end_date=_date_str(dates[-1]),
        execution_policy=ExecutionPolicy(
            timing=timing, delay_bars=delay_bars, max_wait_bars=max_wait_bars
        ),
        cost_policy=CostPolicy(
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
            max_order_value_pct=max_order_value_pct,
        ),
        random_seed=random_seed,
        simulation_time=_date_str(dates[-1]),
        data={"bars": bars_map},
        lineage=RunLineage(run_id=run_id, created_at=_date_str(dates[-1])),
        # 研究/筛选回测默认建模涨跌停：不建模会把一字板当可成交并高估收益。
        price_limit_policy=default_price_limit_policy(),
    )
    return PortfolioEngine().run(
        context=context,
        strategy_config={
            "targets": target_vectors,
            "cash": cash,
            "max_position_pct": max_position_pct,
        },
    )


def _build_portfolio_output(
    result: Any,
    plan: dict[str, Any],
    panel: dict[str, pd.DataFrame],
    symbols: list[str],
    dates: list[Any],
    cash: float,
) -> dict[str, Any]:
    out = _portfolio_output(
        result,
        plan["single"],
        plan["factor_values"],
        plan["ranked"],
        "end_of_period" if plan["segments"] is None else "rebalanced",
    )
    if plan["segments"] is not None:
        _attach_rebalance_attribution(
            out, panel, symbols, dates, plan["segments"], cash
        )
    return out


def run_portfolio(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    cash: float,
    *,
    top_n: int,
    lot_size: int = 100,
    weights: dict[str, float] | None = None,
    rebalance_every: int | None = None,
    rebalance_dates: list[str] | None = None,
    prices: dict[str, float] | None = None,
    segment_cfgs: list[dict[str, Any]] | None = None,
    position_cap: float | None = None,
    fee_rate: float = 0.0003,
    slippage_rate: float = 0.0005,
    timing: str = "next_open",
    delay_bars: int = 1,
    max_wait_bars: int = 10,
    max_order_value_pct: float = 0.1,
    max_position_pct: float = 0.2,
    random_seed: int | None = None,
    run_id: str = "alpha-screen",
    prep: dict[str, FactorPrep] | None = None,
    exposures: list[dict[str, float]] | None = None,
    groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """用静态或定期调仓目标驱动 PortfolioEngine，并返回组合与归因结果。"""
    bars_map, symbols, dates = _panel_to_bars(panel)
    if rebalance_every is not None or rebalance_dates is not None:
        plan = _rebalanced_portfolio_plan(
            alpha_ids,
            panel,
            cash,
            top_n=top_n,
            lot_size=lot_size,
            weights=weights,
            rebalance_every=rebalance_every,
            rebalance_dates=rebalance_dates,
            prices=prices,
            segment_cfgs=segment_cfgs,
            position_cap=position_cap,
            prep=prep,
            exposures=exposures,
            groups=groups,
        )
    else:
        if prices is None:
            prices = _last_close_prices(panel, symbols)
        plan = _static_portfolio_plan(
            alpha_ids,
            panel,
            symbols,
            len(dates),
            cash,
            prices,
            top_n=top_n,
            lot_size=lot_size,
            weights=weights,
            position_cap=position_cap,
            prep=prep,
            exposures=exposures,
            groups=groups,
        )

    result = _drive_engine(
        bars_map,
        dates,
        plan["target_vectors"],
        cash,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        timing=timing,
        delay_bars=delay_bars,
        max_wait_bars=max_wait_bars,
        max_order_value_pct=max_order_value_pct,
        max_position_pct=max_position_pct,
        random_seed=random_seed,
        run_id=run_id,
    )
    return _build_portfolio_output(result, plan, panel, symbols, dates, cash)


def _last_close_prices(
    panel: dict[str, pd.DataFrame], symbols: list[str]
) -> dict[str, float]:
    closed = panel["close"]
    return {sym: float(closed[sym].dropna().iloc[-1]) for sym in symbols}


def _static_portfolio_plan(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    symbols: list[str],
    bar_count: int,
    cash: float,
    prices: dict[str, float],
    *,
    top_n: int,
    lot_size: int,
    weights: dict[str, float] | None,
    position_cap: float | None,
    prep: dict[str, FactorPrep] | None,
    exposures: list[dict[str, float]] | None,
    groups: dict[str, str] | None,
) -> dict[str, Any]:
    screen_out = screen(
        alpha_ids,
        panel,
        prices,
        cash,
        top_n=top_n,
        lot_size=lot_size,
        weights=weights,
        as_of=None,
        prep=prep,
        exposures=exposures,
        groups=groups,
    )
    single = screen_out["targets"]
    if position_cap is not None:
        single = _cap_targets(single, prices, cash, position_cap, lot_size)
    return {
        "target_vectors": {sym: [single.get(sym, 0)] * bar_count for sym in symbols},
        "segments": None,
        "single": single,
        "factor_values": screen_out["factor_values"],
        "ranked": screen_out["ranked"],
    }


def _rebalanced_portfolio_plan(
    alpha_ids: list[str],
    panel: dict[str, pd.DataFrame],
    cash: float,
    *,
    top_n: int,
    lot_size: int,
    weights: dict[str, float] | None,
    rebalance_every: int | None,
    rebalance_dates: list[str] | None,
    prices: dict[str, float] | None,
    segment_cfgs: list[dict[str, Any]] | None,
    position_cap: float | None,
    prep: dict[str, FactorPrep] | None,
    exposures: list[dict[str, float]] | None,
    groups: dict[str, str] | None,
) -> dict[str, Any]:
    generated = segmented_targets(
        alpha_ids,
        panel,
        cash,
        top_n=top_n,
        lot_size=lot_size,
        weights=weights,
        rebalance_every=rebalance_every,
        rebalance_dates=rebalance_dates,
        prices=prices,
        segment_cfgs=segment_cfgs,
        position_cap=position_cap,
        prep=prep,
        exposures=exposures,
        groups=groups,
    )
    last = generated["segments"][-1]
    return {
        "target_vectors": generated["target_vectors"],
        "segments": generated["segments"],
        "single": last["single"],
        "factor_values": last["factor_values"],
        "ranked": last["ranked"],
    }


def _portfolio_output(result, single, factor_values, ranked, sizing):
    return {
        "result": result,
        "nav": [dict(row) for row in result.nav],
        "trades": [dict(trade) for trade in result.trades],
        "targets": single,
        "factor_values": factor_values,
        "ranked": ranked,
        "sizing": sizing,
    }


def _attach_rebalance_attribution(out, panel, symbols, dates, segments, cash):
    date_strs = [_date_str(day) for day in dates]
    decision_dates = [segment["date"] for segment in segments]
    out["segments"] = segments
    out["segment_attribution"] = segment_attribution(
        out["nav"], date_strs, decision_dates, cash, segments=segments
    )
    out["holding_attribution"] = holding_attribution(
        out["nav"],
        date_strs,
        decision_dates,
        cash,
        out["trades"],
        close={sym: list(panel["close"][sym].to_numpy()) for sym in symbols},
    )
