"""验证一条装配策略并把描述符+验证报告写入注册表（供回测 UI 选用）。

示例（用合成行情做一次自检式注册）::

    python scripts/register_assembled_strategy.py \
        --name demo-trend --entry dual_ma --exit stop_loss --synthetic

真实用法请用 ``--bars path/to/bars.json`` 提供行情（``[{date, open, high,
low, close, volume}, ...]``）。验证不过会被拒绝入库。

要一并验证「策略 + 裁判」的合作效果（第 7 项 ``referee_benefit``），加上
``--ump-model data/ump/xxx.json --security-id sh600519``。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.backtest.strategies.adapters import make_entry, make_exit  # noqa: E402
from quant.backtest.strategies.spec import StrategySpec  # noqa: E402
from quant.backtest.strategies.validated_registry import (  # noqa: E402
    StrategyDescriptor,
    default_registry_path,
    load_default_registry,
)
from quant.backtest.strategy_validation import (  # noqa: E402
    ValidationThresholds,
    validate_strategy,
)


def synthetic_bars(n: int = 600, seed: int = 3) -> list[dict]:
    import numpy as np

    rng = np.random.default_rng(seed)
    price = 100.0
    bars = []
    for i in range(n):
        price *= (1 + 0.001 + rng.normal(0, 0.005))
        bars.append({"date": f"2026-{i:05d}", "open": price, "high": price * 1.01,
                     "low": price * 0.99, "close": price, "available": True,
                     "volume": 1_000_000 + i})
    return bars


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--entry", default="dual_ma")
    parser.add_argument("--exit", dest="exit_key", default="stop_loss")
    parser.add_argument("--bars", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--train-bars", type=int, default=250)
    parser.add_argument("--test-bars", type=int, default=60)
    parser.add_argument("--min-oos-sharpe", type=float, default=0.5)
    parser.add_argument("--min-dsr-probability", type=float, default=0.0)
    parser.add_argument("--ump-model", type=Path,
                        help="可选：已训练裁判（联合验证 referee_benefit）")
    parser.add_argument("--security-id", default="sh600519")
    args = parser.parse_args()

    if args.bars:
        bars = json.loads(args.bars.read_text(encoding="utf-8"))
    elif args.synthetic:
        bars = synthetic_bars()
    else:
        print("请提供 --bars 或 --synthetic")
        return 2

    entry = make_entry(args.entry)
    spec = StrategySpec(name=args.name, style="trend", entries=(entry,),
                        exits=(make_exit(args.exit_key),), cash=1_000_000.0)
    thresholds = ValidationThresholds(
        min_oos_sharpe=args.min_oos_sharpe,
        min_dsr_probability=args.min_dsr_probability)
    ump_block = None
    if args.ump_model:
        from quant.ump.integration import load_ump_model, make_signal_blocker

        ump_block = make_signal_blocker(
            load_ump_model(args.ump_model), bars,
            security_id=args.security_id)
    report = validate_strategy(bars, signals=entry.signals,
                               param_grid=({"short": 5, "long": 20},
                                           {"short": 20, "long": 60}),
                               thresholds=thresholds,
                               train_bars=args.train_bars, test_bars=args.test_bars,
                               ump_block=ump_block)

    registry = load_default_registry()
    registry.register(StrategyDescriptor.from_spec(spec), report)
    path = registry.dump(default_registry_path())
    print(f"已注册: {args.name} → {path}")
    for check in report.checks:
        print(f"  {check.name:<20} passed={check.passed} value={check.value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
