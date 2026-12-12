"""训练裁判模型 → 样本外验证 → 登记（供回测 ``portfolio.ump`` 选用）。

自检式登记（合成样本，无需行情）::

    python scripts/register_ump_model.py --name demo-ump --synthetic

真实用法请用 ``--samples path/to/samples.json``，格式为
``[{security_id, entry_date, exit_date, features, pnl}, ...]``
（``label`` 缺失时按 ``pnl > 0`` 推断）。样本外未改善会被拒绝登记；
确需留档研究模型可加 ``--allow-unproven``（会被记为未认证）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.ump.dataset import TradeSample  # noqa: E402
from quant.ump.integration import default_model_dir  # noqa: E402
from quant.ump.main import UmpConfig  # noqa: E402
from quant.ump.registry import (  # noqa: E402
    build_record,
    default_registry_path,
    load_default_registry,
)
from quant.ump.training import train_and_validate  # noqa: E402


def synthetic_samples(n: int = 400) -> list[TradeSample]:
    """合成样本：入场乖离高 → 亏钱，乖离低 → 赚钱（好坏交替，便于切分）。"""
    samples: list[TradeSample] = []
    for i in range(n):
        bad = (i % 2 == 1)
        samples.append(TradeSample(
            security_id="AAA",
            entry_date=f"2026-{i:05d}",
            exit_date=f"2026-{i:05d}-x",
            features={"price_rank_20": 0.9 if bad else 0.2, "vol_5": 0.01},
            pnl=-150.0 if bad else 120.0,
            label=0 if bad else 1,
        ))
    return samples


def load_samples(path: Path) -> list[TradeSample]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    samples: list[TradeSample] = []
    for i, row in enumerate(rows):
        pnl = float(row["pnl"])
        samples.append(TradeSample(
            security_id=str(row.get("security_id", "?")),
            entry_date=str(row.get("entry_date") or f"1900-{i:07d}"),
            exit_date=str(row.get("exit_date") or ""),
            features={k: float(v) for k, v in (row.get("features") or {}).items()},
            pnl=pnl,
            label=int(row.get("label", 1 if pnl > 0 else 0)),
        ))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--components", type=int, default=2)
    parser.add_argument("--bad-ratio-threshold", type=float, default=0.6)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--notes", default="")
    parser.add_argument("--allow-unproven", action="store_true")
    args = parser.parse_args()

    if args.samples:
        samples = load_samples(args.samples)
    elif args.synthetic:
        samples = synthetic_samples()
    else:
        print("请提供 --samples 或 --synthetic")
        return 2

    model, report = train_and_validate(
        samples,
        config=UmpConfig(n_components=args.components,
                         bad_ratio_threshold=args.bad_ratio_threshold),
        train_ratio=args.train_ratio,
    )
    out_dir = args.out_dir or default_model_dir()
    model_path = model.dump(out_dir / f"{args.name}.json")

    registry = load_default_registry()
    registry.register(build_record(args.name, model_path, report,
                                   notes=args.notes),
                      allow_unproven=args.allow_unproven)
    registry_path = registry.dump(default_registry_path())

    oos = report.out_of_sample
    print(f"模型产物: {model_path}")
    print(f"登记表  : {registry_path}")
    print(f"样本切分: train={report.train_size} / test={report.test_size}"
          f"（测试集坏交易 {report.test_bad}）")
    print(f"样本外  : 拦截 {oos['blocked']} 笔，拦对 {oos['correct_blocks']}，"
          f"误拦 {oos['wrong_blocks']}，pnl_delta={oos['pnl_delta']:.4f}，"
          f"improved={report.improved}")
    if not report.improved:
        print("警告：样本外未改善，已按 --allow-unproven 记为未认证模型")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
