"""性能基线 benchmark：与仓库内 benchmarks/0001_baseline.json 做历史对比。

重新生成基线（确认性能变化合理后提交 PR）：
    python -m pytest tests/stress/benchmarks --benchmark-save=baseline --benchmark-storage=benchmarks -q
    Copy-Item benchmarks/<机器目录>/0001_baseline.json benchmarks/baseline.json -Force

CI / 本地对比（Min 统计退化超过 20% 即失败；微基准用 Min 更抗机器噪声）：
    python -m pytest tests/stress/benchmarks --benchmark-compare=benchmarks/baseline.json --benchmark-compare-fail=min:20% --benchmark-storage=benchmarks -q
"""
import importlib
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [
    pytest.mark.stress,
    pytest.mark.performance,
    pytest.mark.benchmark,
]

ROOT = Path(__file__).resolve().parents[3]

STRATEGIES = [
    ("dual_ma", "quant.backtest.strategies.trend.dual_ma"),
    ("macd_zero", "quant.backtest.strategies.trend.macd_zero_axis"),
    ("breakout", "quant.backtest.strategies.trend.breakout"),
    ("turtle", "quant.backtest.strategies.trend.turtle"),
    ("boll_squeeze", "quant.backtest.strategies.mean_reversion.boll_squeeze"),
]


def _make_bars(n: int, start_price: float = 100.0) -> list[dict]:
    start = date(2023, 1, 2)
    return [
        {
            "date": (start + timedelta(days=i)).isoformat(),
            "close": start_price + math.sin(i / 20) * 10 + i * 0.1,
            "open": start_price + math.sin(i / 20) * 10,
            "high": start_price + math.sin(i / 20) * 10 + 1,
            "low": start_price + math.sin(i / 20) * 10 - 1,
            "volume": 1000000 + i * 1000,
        }
        for i in range(n)
    ]


def _baseline_age_days(path: Path, now: date | None = None) -> int | None:
    """读取 pytest-benchmark 基线 JSON 的 datetime 字段，返回距今天数；文件缺失返回 None。"""
    import json
    from datetime import datetime

    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    generated = datetime.fromisoformat(data["datetime"]).date()
    return ((now or date.today()) - generated).days


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_bench_strategy_500days(benchmark, strategy_id, module_path):
    mod = importlib.import_module(module_path)
    bars = _make_bars(500)

    sig = benchmark.pedantic(
        mod.signals, args=(bars, mod.DEFAULT_PARAMS), rounds=10, iterations=1
    )
    assert len(sig) == 500


def test_bench_dual_ma_10k_bars(benchmark):
    mod = importlib.import_module("quant.backtest.strategies.trend.dual_ma")
    bars = _make_bars(10000)

    sig = benchmark.pedantic(
        mod.signals, args=(bars, mod.DEFAULT_PARAMS), rounds=5, iterations=1
    )
    assert len(sig) == 10000


def test_bench_ts_prod_panel(benchmark):
    from quant.factors_zoo.base import ts_prod

    rng = np.random.default_rng(29)
    panel = pd.DataFrame(
        1.0 + rng.random((500, 120)).round(6) * 0.1,
        columns=[f"s{index}" for index in range(120)],
    )
    result = benchmark.pedantic(ts_prod, args=(panel, 15), rounds=5, iterations=1)
    assert result.shape == panel.shape
    assert result.iloc[14:].notna().all().all()


def test_bench_boll_lower_quartile(benchmark):
    from quant.backtest.strategies.mean_reversion.boll_squeeze import (
        _rolling_lower_quartile,
    )

    values = pd.Series(np.random.default_rng(81).normal(0.0, 1.0, 5000))
    result = benchmark.pedantic(
        _rolling_lower_quartile, args=(values, 60), rounds=5, iterations=1
    )
    assert len(result) == len(values)
    assert result.iloc[59:].notna().all()


@pytest.mark.parametrize("n", [10, 400, 500, 10000])
def test_make_bars_dates_are_valid_calendar_dates(n):
    from datetime import datetime

    for bar in _make_bars(n):
        datetime.strptime(bar["date"], "%Y-%m-%d")

    dates = [bar["date"] for bar in _make_bars(n)]
    assert dates == sorted(dates)
    assert len(set(dates)) == n


def test_baseline_age_days_reads_pytest_benchmark_json(tmp_path):
    import json

    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps({"datetime": "2026-09-10T12:00:00"}))
    assert _baseline_age_days(fresh, now=date(2026, 9, 12)) == 2


def test_baseline_age_days_missing_file_returns_none(tmp_path):
    assert _baseline_age_days(tmp_path / "nope.json") is None


def test_baseline_staleness_guard_warns_when_old():
    base = ROOT / "benchmarks" / "baseline.json"
    age = _baseline_age_days(base)
    if age is None:
        pytest.skip("baseline.json 不存在（未生成基线）")
    if age > 30:
        pytest.fail(
            f"baseline.json 已 {age} 天未更新（阈值 30 天），"
            "请重新生成：python -m pytest tests/stress/benchmarks "
            "--benchmark-save=baseline --benchmark-storage=benchmarks -q，"
            "并复制新文件覆盖 benchmarks/baseline.json"
        )
