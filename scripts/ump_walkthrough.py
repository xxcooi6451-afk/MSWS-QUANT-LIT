"""UMP 裁判端到端演示：合成数据 → 回测 → 训练 → 样本外验证 → 对比。

用途：在没有任何真实行情的情况下，完整跑通裁判链路并给出可复现结论。

设计：
  1. 合成价格路径，并在"必亏"的入场点前注入 5 日拉升（把 price_rank 拉高），
     入场后价格回落 → 这类交易亏钱；其余入场点延续上行 → 赚钱。
  2. 用 StrategySpec 装配（entry + private exit）跑组合引擎，产出真实成交。
  3. 从成交构造样本（FIFO 回合 + 开仓日特征），按时间 7:3 切分。
  4. 训练主裁，只在**测试集**上评估；再跑一次挂载裁判的回测做前后对比。

运行：
    python scripts/ump_walkthrough.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.backtest.strategies.adapters import spec_to_strategy_config  # noqa: E402
from quant.backtest.strategies.spec import (  # noqa: E402
    EntrySpec,
    ExitSpec,
    SizingSpec,
    StrategySpec,
)
from quant.context import BacktestContext  # noqa: E402
from quant.lineage import RunLineage  # noqa: E402
from quant.policies import CostPolicy, ExecutionPolicy  # noqa: E402
from quant.portfolio.engine import PortfolioEngine  # noqa: E402
from quant.ump.dataset import build_feature_table, round_trip_samples  # noqa: E402
from quant.ump.integration import attach_ump_risk_chain  # noqa: E402
from quant.ump.main import UmpConfig  # noqa: E402
from quant.ump.training import train_and_validate  # noqa: E402

N_BARS = 600
ENTRY_EVERY = 25
HOLD_BARS = 10


def build_market(seed: int = 11):
    """合成价格：偶数入场点前注入拉升（必亏），奇数入场点延续上行（赚钱）。"""
    rng = np.random.default_rng(seed)
    entries = list(range(20, N_BARS - HOLD_BARS - 1, ENTRY_EVERY))
    prices = [100.0]
    for _i in range(1, N_BARS):
        drift = 0.0008
        prices.append(prices[-1] * (1 + drift + rng.normal(0, 0.004)))

    loser_entries = {entries[i] for i in range(0, len(entries), 2)}
    for idx in loser_entries:
        for offset in range(1, 6):                      # 入场前 5 日拉升
            prices[idx - offset] *= 1.0 + 0.02 * (6 - offset)
        for offset in range(HOLD_BARS + 1):          # 入场后回落
            prices[idx + offset] *= 1.0 - 0.012 * (offset + 1)

    bars = []
    for i, price in enumerate(prices):
        bars.append({
            "date": f"2026-{i // 250:02d}-{i % 250:03d}",
            "open": price * 0.999,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price,
            "available": True,
        })
    entry_signals = [0] * N_BARS
    entry_exits = [0] * N_BARS
    for idx in entries:
        entry_signals[idx] = 1
        entry_exits[min(idx + HOLD_BARS, N_BARS - 1)] = -1
    return bars, entry_signals, entry_exits


def build_spec(entry_signals, entry_exits) -> StrategySpec:
    """固定节奏的入场/出场。

    仓位取 30%：``spec_to_targets`` 按**名义资金**定量，而引擎按**实际现金**
    校验；连续亏损后现金缩水，比例过高会导致后续买单被 insufficient_cash 拒掉。
    （equity 感知的定量留给阶段 4。）
    """
    return StrategySpec(
        name="demo", style="trend",
        entries=(EntrySpec(name="fixed_entry",
                           signals=lambda _b, _p: entry_signals),),
        exits=(ExitSpec(name="fixed_exit",
                        signals=lambda _b, _p: entry_exits),),
        sizing=SizingSpec(fraction=0.3),
        cash=1_000_000.0,
    )


def run_backtest(bars, spec, *, config=None, run_id="r-ump"):
    context = BacktestContext(
        run_id=run_id, strategy_id="ump-demo", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=bars[0]["date"], end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(timing="same_close", max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0003, slippage_rate=0.0,
                               max_order_value_pct=1.0),
        random_seed=0, simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(run_id=run_id,
                           created_at=bars[0]["date"] + "T00:00:00"),
    )
    if config is None:
        config = spec_to_strategy_config(spec, {"AAA": bars})
    config["max_position_pct"] = 1.0
    return PortfolioEngine().run(context=context, strategy_config=config)


def main() -> int:
    bars, entry_signals, entry_exits = build_market()
    bars_map = {"AAA": bars}
    spec = build_spec(entry_signals, entry_exits)

    baseline = run_backtest(bars, spec)
    table = build_feature_table(bars_map)
    samples = round_trip_samples(baseline.trades, table)
    if len(samples) < 20:
        print(f"样本不足（{len(samples)}），请调整合成参数")
        return 1

    model, report = train_and_validate(
        samples, config=UmpConfig(n_components=3, bad_ratio_threshold=0.6,
                                  min_cluster_size=5), train_ratio=0.7)
    print(f"样本 {len(samples)}（坏 {sum(1 for s in samples if s.label == 0)}）→ "
          f"训练 {report.train_size} / 测试 {report.test_size}")
    print(f"拦截簇: {report.blocked_clusters}")
    oos = report.out_of_sample
    print(f"样本外: 拦截 {oos['blocked']}/{oos['total']}，"
          f"拦对 {oos['correct_blocks']}，误拦 {oos['wrong_blocks']}，"
          f"被拦盈亏 {oos['blocked_pnl']}，pnl_delta {oos['pnl_delta']}")

    model_path = model.dump(ROOT / "data" / "ump" / "demo_main.json")
    config = spec_to_strategy_config(spec, bars_map)
    attach_ump_risk_chain(config, model_path=model_path, bars_map=bars_map)
    guarded = run_backtest(bars, spec, config=config, run_id="r-ump-guarded")

    print(f"原始回测成交 {len(baseline.trades)} 笔；"
          f"开裁判后 {len(guarded.trades)} 笔，"
          f"被拒 {len(guarded.metrics.get('rejected', []))} 笔")
    print(f"模型已保存: {model_path}")
    print(json.dumps({"oos": oos}, ensure_ascii=False))
    print("裁判样本外改善" if report.improved else "裁判样本外未改善（不建议启用）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
