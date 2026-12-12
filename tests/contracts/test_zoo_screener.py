"""zoo_screener 批量计算适配契约测试（真实 alpha × 合成 panel，零网络）。"""
import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.factors.preprocess import FactorPrep
from quant.factors.screener import rank_scores
from quant.factors.zoo_screener import (
    _cap_targets,
    _cross_section,
    _date_str,
    _rebuild_bar_shares,
    _resolve_rebalance_dates,
    _segment_ranges,
    compute_factors,
    holding_attribution,
    run_portfolio,
    screen,
    segment_attribution,
    segmented_targets,
)


def _make_panel(n=120, seed=7):
    """确定性合成 OHLCV+ 面板；close 随机游走，确保 vwap != close。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=n)
    symbols = ["AAA", "BBB", "CCC"]
    close = {s: 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.01, n))) for s in symbols}
    panel = {"close": pd.DataFrame(close, index=dates)}
    return panel, dates, symbols


def test_cross_section_last_valid_per_symbol():
    # 宽表带 warmup 前导 NaN / 中间缺口：每标的自后向前取最近一格非 NaN。
    ix = pd.date_range("2026-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {"A": [np.nan, np.nan, 3.0, np.nan, 5.0],
         "B": [1.0, 2.0, 3.0, 4.0, 5.0],
         "C": [np.nan, np.nan, np.nan, np.nan, np.nan]},
        index=ix,
    )
    cs = _cross_section(df, None)
    assert cs == {"A": 5.0, "B": 5.0}   # C 全 NaN 剔除
    # 只取日期 <= as_of 的末尾有效值（B 取到 2.0，A 在 02 之后缺）。
    cs_early = _cross_section(df, "2026-01-02")
    assert cs_early == {"B": 2.0}


def test_cross_section_empty_and_none():
    assert _cross_section(None, None) == {}
    assert _cross_section(pd.DataFrame(), None) == {}


def test_compute_factors_real_alpha_over_panel():
    panel, _, symbols = _make_panel()
    fv = compute_factors(["alpha101_001"], panel)
    assert set(fv) == {"alpha101_001"}
    assert set(fv["alpha101_001"]) == set(symbols)
    for v in fv["alpha101_001"].values():
        assert np.isfinite(v), v


def test_compute_factors_dedup():
    panel, _, symbols = _make_panel()
    fv = compute_factors(["alpha101_001", "alpha101_001"], panel)
    # 自动去重、未重复计算：结果只保留一个键。
    assert list(fv) == ["alpha101_001"]


def test_compute_factors_unknown_alpha_raises():
    # 未知 id 快速失败（防拼写静默丢因子），不静默跳过。
    import pytest
    panel, _, _ = _make_panel()
    with pytest.raises(KeyError):
        compute_factors(["alpha101_001", "no_such_alpha_zzz"], panel)


def _make_ohlc_panel(n=120, seed=11):
    """确定性 OHLC 面板（open/close），供喂 PortfolioEngine。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=n)
    symbols = ["AAA", "BBB", "CCC"]
    close = {s: 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, n)))
             for s in symbols}
    open_ = {}
    for s in symbols:
        o = np.empty(n)
        o[0] = close[s][0]
        o[1:] = close[s][:-1]
        open_[s] = o
    panel = {
        "open": pd.DataFrame(open_, index=dates),
        "close": pd.DataFrame(close, index=dates),
    }
    return panel, dates, symbols


def test_run_portfolio_feeds_targets_to_engine():
    panel, dates, symbols = _make_ohlc_panel()
    out = run_portfolio(["alpha101_001"], panel, cash=1_000_000, top_n=2,
                         max_order_value_pct=1.0, max_position_pct=1.0)
    n = len(dates)
    assert len(out["nav"]) == n                      # 逐 bar NAV 对齐
    assert out["result"].engine_version              # 真走了 PortfolioEngine
    assert len(out["targets"]) == 2                  # top_n 命中

    # 引擎已在上游完成 targets/bars 校验：未命中标的目标为 0、恒非负。
    bought = {t["security_id"] for t in out["trades"]}
    assert len(bought) == 2
    assert bought <= set(out["targets"])
    # 广播为逐 bar 常量：引擎不抛、NAV 随价走。


def test_run_portfolio_top_n_restricts_trades():
    panel, _, symbols = _make_ohlc_panel()
    # 单标的全额买入 + 引擎按真实 open 成交：给足现金余量，确保能成交。
    out = run_portfolio(["alpha101_001"], panel, cash=5_000_000, top_n=1,
                         max_order_value_pct=1.0, max_position_pct=1.0)
    assert len(out["targets"]) == 1
    bought = {t["security_id"] for t in out["trades"]}
    assert len(bought) == 1
    assert bought <= set(out["targets"])
    for qty in out["targets"].values():
        assert qty > 0 and qty % 100 == 0


def test_compute_factors_respects_as_of_slice():
    panel, dates, symbols = _make_panel()
    late = compute_factors(["alpha101_001"], panel, as_of=str(dates[-1].date()))
    early = compute_factors(["alpha101_001"], panel, as_of=str(dates[10].date()))
    assert set(late["alpha101_001"]) == set(symbols)
    # early 仅 ~10 根 bar，低于 min_warmup_bars(25) → 全部 NaN → 无键。
    assert early == {}


def test_compute_factors_ignores_future_perturbation():
    """扰动 as_of 之后的行情，不得改变历史决策日因子值。"""
    import copy
    panel, dates, _ = _make_panel(n=260)
    as_of_idx = 200
    as_of = str(dates[as_of_idx].date())
    alpha_ids = [
        "academic_mkt_rf", "alpha101_001", "alpha101_009",
        "alpha101_010", "alpha101_034", "alpha101_046",
        "alpha101_049", "alpha101_051", "alpha101_056",
        "qlib158_ma60",
    ]

    baseline = compute_factors(alpha_ids, panel, as_of=as_of)
    perturbed = copy.deepcopy(panel)
    perturbed["close"].iloc[as_of_idx + 1:] *= 10.0
    future_changed = compute_factors(alpha_ids, perturbed, as_of=as_of)

    assert set(baseline) == set(alpha_ids)
    assert future_changed == baseline


def test_screen_end_to_end_structure():
    panel, _, symbols = _make_panel()
    prices = dict.fromkeys(symbols, 100.0)
    out = screen(["alpha101_001"], panel, prices, cash=100_000,
                 top_n=2, lot_size=100)
    assert set(out) == {"factor_values", "ranked", "targets"}
    ranked = out["ranked"]
    assert len(ranked) >= 1
    assert ranked[0][1] >= ranked[-1][1]        # 降序
    # targets = 排名前 top_n 标的（略多于现存时只买现存），并保留排名顺序。
    assert len(out["targets"]) == min(2, len(ranked))
    assert list(out["targets"]) == [s for s, _ in ranked[:2]]
    assert set(out["targets"]) <= {s for s, _ in ranked}
    for qty in out["targets"].values():
        assert qty % 100 == 0                   # 整手
        assert qty > 0
    # factor_values 与 ranked 相衔接：rank_scores 消费同样形状。
    assert rank_scores(out["factor_values"])[0] == ranked[0]


def test_rebalance_dates_resolution():
    dates = list(pd.bdate_range("2026-01-01", periods=6))
    fmt = [d.strftime("%Y-%m-%d") for d in dates]
    # 每 N 根 bar 取决策日。
    every = _resolve_rebalance_dates(dates, rebalance_every=2)
    assert every == [fmt[0], fmt[2], fmt[4]]
    # 显式日期优先于 every；无调度返回空列表。
    explicit = _resolve_rebalance_dates(dates, rebalance_dates=["2026-01-02", "2026-01-05"])
    assert explicit == ["2026-01-02", "2026-01-05"]
    both = _resolve_rebalance_dates(dates, rebalance_every=2,
                                    rebalance_dates=["2026-01-03"])
    assert both == ["2026-01-03"]
    assert _resolve_rebalance_dates(dates) == []


def test_segment_ranges_cover_timeline():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-01", periods=6)]
    rng = _segment_ranges(days, [days[0], days[2], days[4]])
    assert set(rng) == {(0, 2), (2, 4), (4, 6)}   # 无缝覆盖到结尾
    # 越界决策日 → 空段（不抛错）。
    assert _segment_ranges(days, ["2030-01-01"]) == [(6, 6)]


def test_segmented_targets_step_change_across_segments():
    panel, dates, symbols = _make_ohlc_panel(n=60, seed=5)
    out = segmented_targets(["alpha101_001"], panel, cash=1_000_000,
                            top_n=2, rebalance_every=20)
    vec = out["target_vectors"]
    n = len(dates)
    # 对齐 bars、恒非负（引擎上游校验契约）。
    for s in symbols:
        assert len(vec[s]) == n
        assert all(v >= 0 for v in vec[s])
    assert len(out["segments"]) == 3
    # 段内逐 bar 目标 = 该段决策 single（跨段即 step-change）。
    for idx, seg in enumerate(out["segments"]):
        start = idx * 20
        end = min((idx + 1) * 20, n)
        for sym in symbols:
            expected = seg["single"].get(sym, 0)
            assert all(vec[sym][b] == expected for b in range(start, end))


def test_run_portfolio_rebalance_segments_and_trades():
    panel, dates, symbols = _make_ohlc_panel(n=90, seed=21)
    out = run_portfolio(["alpha101_001"], panel, cash=2_000_000,
                        top_n=2, rebalance_every=30,
                        max_order_value_pct=1.0, max_position_pct=1.0)
    n = len(dates)
    assert len(out["nav"]) == n
    assert "segments" in out
    assert len(out["segments"]) == 3
    assert out["result"].engine_version
    assert set(out["targets"]) <= set(symbols)
    # 跨段边界至少触发一次调仓（买入或换仓/卖出）。
    assert len(out["trades"]) >= 1


def test_run_portfolio_rebalance_step_change_drives_rotation():
    # step-change 换仓语义：某段未再选中的原持仓 target 归 0 → 引擎 sell，
    # 新选中的标的 → buy。真实 alpha × 确定性 panel（决策日取靠后 bar 回避 warmup）。
    panel, dates, symbols = _make_ohlc_panel(n=140, seed=3)
    cash = 2_000_000
    reb = [_date_str(d) for d in dates[60::25]]
    out = run_portfolio(["alpha101_001"], panel, cash=cash,
                        top_n=2, rebalance_dates=reb,
                        max_order_value_pct=1.0, max_position_pct=1.0)
    segs = out["segments"]
    assert len(segs) >= 2
    sells = {t["security_id"] for t in out["trades"] if t["side"] == "sell"}
    assert sells, "期望跨段边界出现换出卖出交易"
    # 原持仓在后续段未被再选中 → 持有集合收缩处，换出标的必须已触发 sell。
    held = set()
    for seg in segs:
        current = set(seg["single"])
        for old in held - current:
            assert old in sells, (old, seg["date"])
        held = current


def test_run_portfolio_default_has_no_segments():
    panel, _, _ = _make_ohlc_panel()
    out = run_portfolio(["alpha101_001"], panel, cash=1_000_000, top_n=2)
    # 无 rebalance 调度保持单期语义：不出分段明细。
    assert "segments" not in out


def test_cap_targets_rounds_down_and_drops_empty():
    tar = {"A": 1000, "B": 100, "C": 800}
    px = {"A": 10.0, "B": 1000.0, "C": 20.0}
    # cash=10000, cap=0.5 → cap_notional=5000：
    #   A: 名义 1000*10=10000>5000 → floor(5000/10/100)*100=500
    #   B: 名义 >5000 但 floor(5000/1000/100)=0 手 → 剔除
    #   C: 名义 16000>5000 → floor(5000/20/100)*100=200
    out = _cap_targets(tar, px, 10000, 0.5, 100)
    assert out == {"A": 500, "C": 200}


def test_segmented_targets_position_cap():
    # 决策日取靠后 bar，规避 alpha101_001 warmup(≈20 根) 全 NaN；每段应非空。
    panel, dates, symbols = _make_ohlc_panel(n=140, seed=5)
    cash = 1_000_000
    reb = [_date_str(d) for d in dates[70::25]]
    out = segmented_targets(["alpha101_001"], panel, cash,
                            top_n=2, rebalance_dates=reb, position_cap=0.2)
    cap_notional = cash * 0.2
    assert len(out["segments"]) >= 1
    for seg in out["segments"]:
        single = seg["single"]
        px = panel["close"].loc[seg["date"]]
        assert len(single) >= 1
        for sid, qty in single.items():
            # 每标的封顶名义 ≤ cash × position_cap（整手取整容差）。
            assert qty * float(px[sid]) <= cap_notional * 1.0001, (sid, qty)


def test_segmented_targets_position_cap_invalid_rejected():
    panel, _, _ = _make_ohlc_panel(n=30, seed=3)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ConfigurationError):
            segmented_targets(["alpha101_001"], panel, 1_000_000,
                              top_n=2, position_cap=bad)


def test_segmented_targets_segment_cfgs_vary_top_n():
    panel, dates, symbols = _make_ohlc_panel(n=90, seed=9)
    out = segmented_targets(
        ["alpha101_001"], panel, cash=2_000_000,
        top_n=2, rebalance_every=30,
        segment_cfgs=[{"top_n": 1}, {"top_n": 2}, {"top_n": 3}])
    segs = out["segments"]
    assert len(segs) == 3
    # 逐段 top_n 生效且互不影响。
    assert len(segs[0]["single"]) <= 1
    assert len(segs[1]["single"]) <= 2
    assert len(segs[2]["single"]) <= 3
    vec = out["target_vectors"]
    n = len(dates)
    for s in symbols:
        assert len(vec[s]) == n
    # 缺省回落全局：未给覆盖的段仍用全局 top_n。
    assert len(segs[1]["single"]) == 2


def test_segmented_targets_segment_cfgs_prices_override():
    panel, dates, symbols = _make_ohlc_panel(n=60, seed=11)
    fixed_price = dict.fromkeys(symbols, 10.0)
    out = segmented_targets(
        ["alpha101_001"], panel, cash=1_000_000, top_n=1,
        rebalance_every=20,
        segment_cfgs=[{"prices": fixed_price}, {"prices": fixed_price},
                      {"prices": fixed_price}])
    # 各段用固定价格定仓：期数 = floor(capacity/10/100)*100 满仓一手。
    for seg in out["segments"]:
        for qty in seg["single"].values():
            assert 0 < qty <= 1_000_000 // 10
            assert qty % 100 == 0


def test_screen_default_standard_prep_standardizes():
    # prep 缺省（None）回落 STANDARD_PREP（去极值+标准化）：factor_values 均值≈0。
    panel, _, _ = _make_panel()
    prices = dict.fromkeys(["AAA", "BBB", "CCC"], 100.0)
    out = screen(["alpha101_001"], panel, prices, cash=100_000, top_n=2)
    vals = list(out["factor_values"]["alpha101_001"].values())
    assert len(vals) >= 2
    assert abs(sum(vals) / len(vals)) < 1e-6          # STANDARD_PREP 标准化


def test_screen_neutralize_requires_exposures_or_groups():
    # neutralize 配方缺 exposures/groups → apply 抛 ConfigurationError（不静默）。
    panel, _, _ = _make_panel()
    prices = dict.fromkeys(["AAA", "BBB", "CCC"], 100.0)
    prep = FactorPrep(name="minrisk", neutralize=True)
    with pytest.raises(ConfigurationError):
        screen(["alpha101_001"], panel, prices, cash=100_000, top_n=2,
               prep={"alpha101_001": prep})


def test_screen_neutralize_with_groups():
    # 每组单标的 → 组内残差=0（确定性），groups 透传生效。
    panel, _, symbols = _make_panel(n=90, seed=4)
    prices = dict.fromkeys(symbols, 100.0)
    prep = FactorPrep(name="g", neutralize=True, standardize=False)
    groups = {s: f"g{i}" for i, s in enumerate(symbols)}
    out = screen(["alpha101_001"], panel, prices, cash=100_000, top_n=2,
                 prep={"alpha101_001": prep}, groups=groups)
    fv = out["factor_values"]["alpha101_001"]
    assert set(fv) == set(symbols)
    assert all(abs(v) < 1e-9 for v in fv.values())


def test_segment_cfgs_prep_per_segment_override():
    # 逐段 prep override：段0 standard（标准化）、段1 identity（直通原始值）、
    # 段2 无覆盖且全局 None → 回落 STANDARD_PREP（仍标准化）。
    panel, dates, symbols = _make_ohlc_panel(n=150, seed=23)
    identity = FactorPrep(name="raw", winsorize=False, neutralize=False,
                          standardize=False)
    reb = [_date_str(d) for d in dates[55::45]]
    assert len(reb) == 3
    out = segmented_targets(
        ["alpha101_001"], panel, cash=2_000_000, top_n=2,
        rebalance_dates=reb,
        segment_cfgs=[
            {"prep": {"alpha101_001": FactorPrep(name="standard")}},
            {"prep": {"alpha101_001": identity}},
            {},
        ])
    segs = out["segments"]
    assert len(segs) == 3
    for idx, seg in enumerate(segs):
        raw = compute_factors(
            ["alpha101_001"], panel, as_of=seg["date"],
            prep={"alpha101_001": identity})
        fx = seg["factor_values"]["alpha101_001"]
        if idx == 1:
            assert fx == raw["alpha101_001"]           # identity → 原始值
        else:
            vals = list(fx.values())                   # standard / 回落 STANDARD_PREP 均标准化
            assert abs(sum(vals) / len(vals)) < 1e-6


_METRICS_KEYS = ("total_return", "annual_return", "max_drawdown",
                 "sharpe", "win_rate", "days", "final_value")


def _mk_nav(values, date_strs):
    return [{"date": d, "value": float(v)}
            for d, v in zip(date_strs, values, strict=False)]


def test_segment_attribution_single_segment_exact_telescope():
    # 单段：contribution_pct 精确等于全程 total_return（初始现金 = nav0）。
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03"]
    nav = _mk_nav([100.0, 110.0, 121.0], date_strs)
    att = segment_attribution(nav, date_strs, [date_strs[0]], cash=100.0)
    assert att["cash"] == 100.0
    assert att["total_return_pct"] == pytest.approx(21.0)
    seg = att["segments"][0]
    assert len(att["segments"]) == 1
    assert seg["range"] == [0, 3]
    assert seg["days"] == 3
    assert seg["nav"] == {"start": 100.0, "end": 121.0}
    assert seg["return_pct"] == pytest.approx(21.0)
    assert seg["profit"] == pytest.approx(21.0)
    assert seg["contribution_pct"] == pytest.approx(21.0)
    assert all(k in seg["metrics"] for k in _METRICS_KEYS)
    assert seg["metrics"]["days"] == 3
    # telescope：单段贡献和 == 全程总收益。
    assert sum(s["contribution_pct"] for s in att["segments"]) == \
        pytest.approx(att["total_return_pct"], abs=1e-6)
    assert att["best"] == {"date": "2026-01-01", "return_pct": 21.0}
    assert att["worst"] == {"date": "2026-01-01", "return_pct": 21.0}


def test_segment_attribution_multi_segment_best_worst_telescope():
    # 三段：返回各异（-10 / +11.11 / +30），best/worst 正确；贡献和精确 telescope。
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 7)]
    nav = _mk_nav([100.0, 110.0, 90.0, 120.0, 100.0, 130.0], date_strs)
    att = segment_attribution(nav, date_strs,
                              [date_strs[0], date_strs[2], date_strs[4]],
                              cash=100.0)
    segs = att["segments"]
    assert len(segs) == 3
    ranges = [s["range"] for s in segs]
    assert ranges == [[0, 2], [2, 4], [4, 6]]        # 无缝覆盖到结尾
    assert [s["return_pct"] for s in segs] == \
        pytest.approx([-10.0, 11.11, 30.0], abs=0.01)
    assert att["best"] == {"date": "2026-01-05", "return_pct": 30.0}
    assert att["worst"] == {"date": "2026-01-01", "return_pct": -10.0}
    # telescope：贡献和精确等于全程总收益。
    assert sum(s["contribution_pct"] for s in segs) == \
        pytest.approx(att["total_return_pct"], abs=1e-6)


def test_segment_attribution_attaches_holdings_ranked():
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 5)]
    nav = _mk_nav([100.0, 110.0, 121.0, 130.0], date_strs)
    segments = [
        {"date": date_strs[0], "single": {"AAA": 100}, "ranked": [("AAA", 1.0)]},
        {"date": date_strs[2], "single": {"BBB": 200}, "ranked": [("BBB", 2.0)]},
    ]
    att = segment_attribution(nav, date_strs,
                              [date_strs[0], date_strs[2]], cash=100.0,
                              segments=segments)
    assert att["segments"][0]["holdings"] == {"AAA": 100}
    assert att["segments"][0]["ranked"] == [("AAA", 1.0)]
    assert att["segments"][1]["holdings"] == {"BBB": 200}
    # 无 segments 时不带 holdings/ranked 键。
    att_plain = segment_attribution(nav, date_strs,
                                    [date_strs[0], date_strs[2]], cash=100.0)
    assert "holdings" not in att_plain["segments"][0]


def test_segment_attribution_short_last_segment_zero_metrics():
    # 末段仅 1 bar（len<2）→ metrics 零占位，不崩溃。
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    nav = _mk_nav([100.0, 110.0, 121.0, 130.0], date_strs)
    att = segment_attribution(nav, date_strs, [date_strs[3]], cash=100.0)
    seg = att["segments"][0]
    assert seg["days"] == 1
    assert seg["return_pct"] == 0.0
    assert seg["profit"] == 0.0
    assert seg["metrics"] == dict.fromkeys(_METRICS_KEYS, 0.0)
    assert att["total_return_pct"] == pytest.approx(30.0)   # 全程仍正常
    assert att["best"] == {"date": "2026-01-04", "return_pct": 0.0}


def test_segment_attribution_insufficient_nav_zero_structure():
    single = [{"date": "2026-01-01", "value": 100.0}]
    assert segment_attribution(single, ["2026-01-01"], ["2026-01-01"],
                               cash=100.0) == {
        "cash": 100.0, "total_return_pct": 0.0,
        "segments": [], "best": None, "worst": None,
    }
    empty = segment_attribution([], [], [], cash=100.0)
    assert empty["segments"] == [] and empty["best"] is None


def test_run_portfolio_rebalance_has_segment_attribution():
    panel, _, _ = _make_ohlc_panel(n=90, seed=21)
    out = run_portfolio(["alpha101_001"], panel, cash=2_000_000,
                        top_n=2, rebalance_every=30)
    assert "segment_attribution" in out
    att = out["segment_attribution"]
    assert att["cash"] == 2_000_000.0
    assert len(att["segments"]) == len(out["segments"])
    # telescope：贡献和 ≈ 全程总收益（初始现金=nav0，仅受逐段 round(2) 影响）。
    assert sum(s["contribution_pct"] for s in att["segments"]) == \
        pytest.approx(att["total_return_pct"], abs=0.05)
    for seg in att["segments"]:
        assert all(k in seg["metrics"] for k in _METRICS_KEYS)
        assert "holdings" in seg and "ranked" in seg   # 已附 segments 明细
    # 静态单期模式不出 segment_attribution。
    out_static = run_portfolio(["alpha101_001"], panel, cash=1_000_000, top_n=2)
    assert "segment_attribution" not in out_static


def test_rebuild_bar_shares_buy_sell_accumulates():
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy", "qty": 100.0},
        {"security_id": "AAA", "date": "2026-01-03", "side": "sell", "qty": 40.0},
        {"security_id": "BBB", "date": "2026-01-02", "side": "buy", "qty": 50.0},
    ]
    shares = _rebuild_bar_shares(date_strs, trades)
    assert shares["AAA"] == [100.0, 100.0, 60.0, 60.0]
    assert shares["BBB"] == [0.0, 50.0, 50.0, 50.0]


def test_rebuild_bar_shares_no_trades_empty_and_ignores_unknown_date():
    date_strs = ["2026-01-01", "2026-01-02"]
    assert _rebuild_bar_shares(date_strs, []) == {}
    trades = [{"security_id": "AAA", "date": "2099-01-01", "side": "buy", "qty": 1.0}]
    assert _rebuild_bar_shares(date_strs, trades) == {"AAA": [0.0, 0.0]}


def _mk_seg_nav():
    # 3 bars, cash=1000；SEG decides at bar0. AAA 只持有一路涨，BBB 无持仓。
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03"]
    nav = _mk_nav([1000.0, 1100.0, 1210.0], date_strs)
    return date_strs, nav


def test_holding_attribution_single_yes_buyer_peak_contrib_filed():
    date_strs, nav = _mk_seg_nav()
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy",
         "price": 10.0, "qty": 100.0, "fee": 0.3},
    ]
    close = {"AAA": [10.0, 11.0, 12.1]}
    att = holding_attribution(nav, date_strs, [date_strs[0]], 1000.0,
                              trades, close=close)
    assert att["cash"] == 1000.0
    seg = att["segments"][0]
    assert seg["range"] == [0, 3]
    assert seg["days"] == 3
    assert seg["total_return_pct"] == pytest.approx(21.0)
    assert seg["contribution_pct"] == pytest.approx(21.0)
    h = seg["holdings"][0]
    assert h["security_id"] == "AAA"
    assert h["mv_start"] == pytest.approx(1000.0)
    assert h["mv_end"] == pytest.approx(1210.0)
    assert h["return_pct"] == pytest.approx(21.0)
    assert h["avg_weight"] == pytest.approx(1.0)
    assert h["contribution_pct"] == pytest.approx(21.0, abs=0.01)
    total = sum(x["contribution_pct"] for x in seg["holdings"]) \
        + seg["residual"]["contribution_pct"]
    assert total == pytest.approx(seg["contribution_pct"], abs=1e-6)


def test_holding_attribution_residual_absorbs_fees():
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03"]
    nav = _mk_nav([1000.0, 1099.0, 1208.0], date_strs)
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy",
         "price": 10.0, "qty": 100.0, "fee": 1.0},
    ]
    close = {"AAA": [10.0, 11.0, 12.1]}
    att = holding_attribution(nav, date_strs, [date_strs[0]], 1000.0,
                              trades, close=close)
    seg = att["segments"][0]
    contrib = sum(x["contribution_pct"] for x in seg["holdings"])
    assert contrib + seg["residual"]["contribution_pct"] == \
        pytest.approx(seg["contribution_pct"], abs=1e-6)
    assert seg["residual"]["label"] == "fees_cash_timing_unallocated"


def test_holding_attribution_multisegment_best_worst_telescope():
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 7)]
    nav = _mk_nav([1000.0, 1100.0, 900.0, 1200.0, 1000.0, 1300.0], date_strs)
    close = {s: [x / 100.0 for x in [1000, 1100, 900, 1200, 1000, 1300]]
             for s in ["AAA", "BBB"]}
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy",
         "price": 10.0, "qty": 100.0, "fee": 0.0},
    ]
    att = holding_attribution(nav, date_strs,
                              [date_strs[0], date_strs[2], date_strs[4]],
                              1000.0, trades, close=close)
    segs = att["segments"]
    assert len(segs) == 3
    assert [s["range"] for s in segs] == [[0, 2], [2, 4], [4, 6]]
    for s in segs:
        total = sum(x["contribution_pct"] for x in s["holdings"]) \
            + s["residual"]["contribution_pct"]
        assert total == pytest.approx(s["contribution_pct"], abs=1e-6)
    assert att["best"] == {"date": date_strs[4], "return_pct": 30.0}
    assert att["worst"] == {"date": date_strs[0], "return_pct": -10.0}


def test_holding_attribution_insufficient_nav_zero_structure():
    single = [{"date": "2026-01-01", "value": 100.0}]
    att = holding_attribution(single, ["2026-01-01"], ["2026-01-01"],
                              100.0, [], close={})
    assert att == {"cash": 100.0, "segments": [], "best": None, "worst": None}


def test_holding_attribution_holdings_sorted_full_fields():
    # spec#2: holdings 按 |contribution_pct| 降序，六字段齐全
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 7)]
    nav = _mk_nav([1000.0, 1100.0, 1200.0, 1150.0, 1250.0, 1300.0], date_strs)
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy",
         "price": 10.0, "qty": 50.0, "fee": 0.0},
        {"security_id": "BBB", "date": "2026-01-01", "side": "buy",
         "price": 5.0, "qty": 100.0, "fee": 0.0},
    ]
    close = {"AAA": [10.0, 12.0, 13.0, 11.0, 12.0, 13.0],
             "BBB": [5.0, 4.8, 4.6, 4.7, 4.5, 4.4]}
    att = holding_attribution(nav, date_strs, [date_strs[0]], 1000.0,
                              trades, close=close)
    hs = att["segments"][0]["holdings"]
    assert len(hs) == 2
    contribs = [h["contribution_pct"] for h in hs]
    assert [abs(c) for c in contribs] == sorted(
        [abs(c) for c in contribs], reverse=True)
    # AAA 涨 BBB 跌：AAA 贡献绝对值更大排前
    assert hs[0]["security_id"] == "AAA"
    assert hs[0]["contribution_pct"] > 0 > hs[1]["contribution_pct"]
    for h in hs:
        assert set(h.keys()) == {"security_id", "mv_start", "mv_end",
                                 "avg_weight", "return_pct",
                                 "contribution_pct"}
        assert isinstance(h["mv_start"], float)
        assert isinstance(h["avg_weight"], float)


def test_holding_attribution_empty_trades_zero_holdings_residual():
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 4)]
    nav = _mk_nav([1000.0, 1100.0, 1210.0], date_strs)
    att = holding_attribution(nav, date_strs, [date_strs[0]], 1000.0,
                              [], close={})
    seg = att["segments"][0]
    assert seg["holdings"] == []
    assert seg["residual"]["contribution_pct"] == \
        pytest.approx(seg["contribution_pct"], abs=1e-6)


def test_holding_attribution_missing_close_folds_to_residual():
    date_strs = [f"2026-01-{d:02d}" for d in range(1, 4)]
    nav = _mk_nav([1000.0, 1100.0, 1210.0], date_strs)
    trades = [
        {"security_id": "AAA", "date": "2026-01-01", "side": "buy",
         "price": 10.0, "qty": 100.0, "fee": 0.0},
        {"security_id": "BBB", "date": "2026-01-01", "side": "buy",
         "price": 5.0, "qty": 100.0, "fee": 0.0},
    ]
    # AAA 有价、BBB 缺价（全部卷积进 residual）
    close = {"AAA": [10.0, 10.5, 11.0], "BBB": [float("nan")] * 3}
    att = holding_attribution(nav, date_strs, [date_strs[0]], 1000.0,
                              trades, close=close)
    seg = att["segments"][0]
    ids = [h["security_id"] for h in seg["holdings"]]
    assert ids == ["AAA"] and "BBB" not in ids
    assert seg["residual"]["label"] == "unallocated_mv"
    total = sum(x["contribution_pct"] for x in seg["holdings"]) \
        + seg["residual"]["contribution_pct"]
    assert total == pytest.approx(seg["contribution_pct"], abs=1e-6)


def test_holding_attribution_short_segment_zero():
    date_strs = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    nav = _mk_nav([1000.0, 1100.0, 1210.0, 1300.0], date_strs)
    trades = [{"security_id": "AAA", "date": date_strs[0], "side": "buy",
               "price": 10.0, "qty": 100.0, "fee": 0.0}]
    close = {"AAA": [10.0, 11.0, 12.1, 13.0]}
    att = holding_attribution(nav, date_strs, [date_strs[3]], 1000.0,
                              trades, close=close)
    seg = att["segments"][0]
    assert seg["days"] == 1
    assert seg["holdings"] == []
    assert seg["contribution_pct"] == 0.0
    assert seg["residual"]["contribution_pct"] == 0.0

def test_run_portfolio_rebalance_has_holding_attribution():
    panel, _, _ = _make_ohlc_panel(n=90, seed=21)
    out = run_portfolio(['alpha101_001'], panel, cash=2_000_000,
                        top_n=2, rebalance_every=30)
    assert 'holding_attribution' in out
    att = out['holding_attribution']
    assert att['cash'] == 2_000_000.0
    assert len(att['segments']) == len(out['segments'])
    sa = out['segment_attribution']['segments']
    for seg, sab in zip(att['segments'], sa, strict=False):
        assert seg['contribution_pct'] == pytest.approx(
            sab['contribution_pct'], abs=0.01)
        assert seg['total_return_pct'] == pytest.approx(
            sab['return_pct'], abs=0.01)
        total = sum(x['contribution_pct'] for x in seg['holdings']) \
            + seg['residual']['contribution_pct']
        assert total == pytest.approx(seg['contribution_pct'], abs=0.01)
    out_static = run_portfolio(['alpha101_001'], panel, cash=1_000_000, top_n=2)
    assert 'holding_attribution' not in out_static


def test_run_portfolio_static_sizing_is_disclosed():
    panel, _, _ = _make_ohlc_panel()
    out = run_portfolio(["alpha101_001"], panel, cash=1_000_000, top_n=2)
    assert out["sizing"] == "end_of_period"
