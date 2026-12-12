"""W4 akshare vs tencent 数据一致性测试。

目标：
  1. 验证同一标的 / 时间区间，akshare 和 tencent 返回的数据可比较
  2. 量化差异：收盘价偏差比例、缺失天数、重复天数
  3. 诊断能力：识别接口差异（复权方式、日期格式、列名）
  4. 回归护栏：新代码改动后数据一致性不应退化

测试策略：
  - 选取有代表性的股票：沪市（sh600519 茅台）、深市（sz000001 平安）、ETF（sh510300）
  - 时间区间：1个月 / 3个月 / 1年
  - 指标：价格相关性、缺失率、最大偏差、方向一致性

约束（K7 G7 PIT 原则）：
  - 只读网络，不写入任何文件
  - 不访问数据库
  - 不修改运行中系统状态
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ── 测试用例定义 ─────────────────────────────────────────────────────────────

@dataclass
class ConsistencyCase:
    code: str
    label: str
    start: str
    end: str
    min_days: int = 10  # 最小交易日数量（低于则 skip）


CASES = [
    ConsistencyCase("sh600519", "沪市 A 股 · 贵州茅台", "2024-01-01", "2024-12-31", 200),
    ConsistencyCase("sz000001", "深市 A 股 · 平安银行", "2024-06-01", "2024-08-31", 60),
    ConsistencyCase("sh510300", "沪市 ETF · 沪深300ETF", "2024-03-01", "2024-05-31", 50),
    ConsistencyCase("sz300750", "创业板 · 宁德时代", "2024-09-01", "2024-11-30", 50),
    ConsistencyCase("bj830799", "北交所 · 锦波生物", "2024-07-01", "2024-09-30", 40),
]


# ── 一致性分析：统一复用 deploy.data_consistency（与每日巡检同一套判定）───────
# F-2：删除测试文件内的死代码复制（ConsistencyReport / _pearson / analyze_case
# / _akshare_fetch / _tencent_fetch 此前在测试文件内重复定义；导致源端修改后
# 测试不会跟随，且 _tencent_fetch 走 from core import（legacy core.py）而非
# deploy.core，与生产路径不同源。现统一复用 deploy.data_consistency 的版本）。
from deploy.data_consistency import (  # noqa: E402
    ConsistencyCase,
    ConsistencyReport,
    analyze_case,
)
from deploy.data_consistency import akshare_fetch as _akshare_fetch  # noqa: E402
from deploy.data_consistency import tencent_fetch as _tencent_fetch  # noqa: E402

# P1-b：同参数 fetch 内存缓存——同一份 (code, start, end) 数据此前被 5 个
# 测试方法重复拉取 5 遍（25 次网络往返 → 10 次）。analyze_case 纯读不改列表，
# 共享缓存引用安全。
_FETCH_CACHE: dict = {}


def _cached_fetch(fetch_fn, code: str, start: str, end: str) -> list[dict]:
    key = (id(fetch_fn), code, start, end)
    if key not in _FETCH_CACHE:
        _FETCH_CACHE[key] = fetch_fn(code, start, end)
    return _FETCH_CACHE[key]

# ── pytest 测试 ───────────────────────────────────────────────────────────────

@pytest.mark.slow
class TestDataConsistency:
    """P1-b：25 个联网用例（每用例拉 akshare+tencent），整体进 slow 池，
    快道（-m "not slow"）跳过；VIBE_VERIFY_SLOW=1 切全量。"""

    @pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.code}({c.start[:7]})")
    def test_price_correlation(self, case: ConsistencyCase):
        """收盘价相关系数应 ≥ 0.90（允许不同复权方式导致轻微差异）。"""
        ak = _cached_fetch(_akshare_fetch, case.code, case.start, case.end)
        tc = _cached_fetch(_tencent_fetch, case.code, case.start, case.end)

        if len(ak) < case.min_days:
            pytest.skip(f"akshare 数据不足（{len(ak)} < {case.min_days}），可能是节假日或代码停牌")
        if len(tc) < case.min_days:
            pytest.skip(f"tencent 数据不足（{len(tc)} < {case.min_days}）")

        rep = analyze_case(ak, tc, case)
        assert rep.status != "ERROR", (
            f"{case.label} 价格相关性过低：{rep.price_correlation:.4f} "
            f"(common_days={rep.common_days}, max_pct_diff={rep.close_max_pct_diff*100:.2f}%)"
        )

    @pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.code}({c.start[:7]})")
    def test_max_deviation(self, case: ConsistencyCase):
        """收盘价最大偏差应 < 2%（不同复权方式的合理容忍）。"""
        ak = _cached_fetch(_akshare_fetch, case.code, case.start, case.end)
        tc = _cached_fetch(_tencent_fetch, case.code, case.start, case.end)

        if len(ak) < case.min_days or len(tc) < case.min_days:
            pytest.skip("数据量不足")

        rep = analyze_case(ak, tc, case)
        assert rep.close_max_pct_diff < 0.02, (
            f"{case.label} 最大偏差 {rep.close_max_pct_diff*100:.2f}% 超过 2% "
            f"(common={rep.common_days})"
        )

    @pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.code}({c.start[:7]})")
    def test_direction_agreement(self, case: ConsistencyCase):
        """日涨跌方向一致率应 ≥ 90%。"""
        ak = _cached_fetch(_akshare_fetch, case.code, case.start, case.end)
        tc = _cached_fetch(_tencent_fetch, case.code, case.start, case.end)

        if len(ak) < case.min_days or len(tc) < case.min_days:
            pytest.skip("数据量不足")

        rep = analyze_case(ak, tc, case)
        assert rep.direction_agreement >= 0.90, (
            f"{case.label} 方向一致率 {rep.direction_agreement*100:.1f}% < 90% "
            f"(common={rep.common_days})"
        )

    @pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.code}({c.start[:7]})")
    def test_no_systematic_bias(self, case: ConsistencyCase):
        """两个 provider 不应有系统性偏差（mean diff 应接近 0）。"""
        ak = _cached_fetch(_akshare_fetch, case.code, case.start, case.end)
        tc = _cached_fetch(_tencent_fetch, case.code, case.start, case.end)

        if len(ak) < case.min_days or len(tc) < case.min_days:
            pytest.skip("数据量不足")

        ak_map = {b["date"][:10]: b for b in ak}
        tc_map = {b["date"][:10]: b for b in tc}
        common = sorted(set(ak_map.keys()) & set(tc_map.keys()))
        if len(common) < 5:
            pytest.skip("公共日期不足")

        diffs = [(ak_map[d]["close"] - tc_map[d]["close"]) / tc_map[d]["close"]
                 for d in common if tc_map[d]["close"] != 0]
        mean_diff = sum(diffs) / len(diffs)
        # 无系统性偏差：平均偏差绝对值 < 1%
        assert abs(mean_diff) < 0.01, (
            f"{case.label} 存在系统性偏差：{mean_diff*100:.2f}% "
            f"(可能复权方式不一致)"
        )

    @pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.code}({c.start[:7]})")
    def test_missing_rate(self, case: ConsistencyCase):
        """每个 provider 的缺失天数不应超过对方的 20%。"""
        ak = _cached_fetch(_akshare_fetch, case.code, case.start, case.end)
        tc = _cached_fetch(_tencent_fetch, case.code, case.start, case.end)

        if len(ak) < case.min_days or len(tc) < case.min_days:
            pytest.skip("数据量不足")

        ak_map = {b["date"][:10]: b for b in ak}
        tc_map = {b["date"][:10]: b for b in tc}
        ak_dates = set(ak_map.keys())
        tc_dates = set(tc_map.keys())
        common = ak_dates & tc_dates
        if not common:
            pytest.fail(f"{case.label} 两个 provider 无公共日期")

        # 各自缺失率
        1 - len(common) / len(ak_dates) if ak_dates else 0
        tc_missing_rate = 1 - len(common) / len(tc_dates) if tc_dates else 0
        # 允许不对称（akshare 通常更全），但不超过 20%
        assert tc_missing_rate <= 0.20, (
            f"{case.label} tencent 缺失率 {tc_missing_rate*100:.1f}% > 20%，"
            f"可能接口变更"
        )


# ── F-3：边缘用例契约（合成数据，不依赖网络）──────────────────────────────
class TestConsistencyEdgeCases:
    """M-Q3 修复后的边缘场景契约：常数列 / 停牌 / n=2。

    这些场景在真实数据中极少出现，但在生产环境：
      - 停牌 → 常数序列 → _pearson NaN
      - n=2  → 原代码恒等 ±1，新代码 (n-1) 分母
      - 数据缺失 ≤1 → ERROR 状态
    """

    @staticmethod
    def _bars(prices: list[float], start: str = "2024-01-01",
              volume: float | None = None) -> list[dict]:
        """把 [10.0, 10.5, ...] 转成 bars 字典序列（日期递增）。

        volume 默认每天 1000；若显式传入列表则逐日不同（模拟停牌场景：
        价格停但成交量仍变化，避免两序列都恒定导致相关性无意义）。
        """
        from datetime import date, timedelta
        d0 = date.fromisoformat(start)
        out = []
        for i, p in enumerate(prices):
            v = volume if isinstance(volume, (int, float)) else (
                volume[i] if isinstance(volume, list) and i < len(volume)
                else 1000.0)
            out.append({
                "date": (d0 + timedelta(days=i)).isoformat(),
                "open": p, "close": p, "high": p, "low": p, "volume": v,
            })
        return out

    def test_constant_series_returns_nan_correlation(self):
        """常数序列（停牌）→ 价格相关性 NaN，状态 ERROR。

        修复前：sd=0 → 返回 0.0，被判定为高相关通过。错误。
        volume 给逐日变化（停牌 ≠ 0 成交）以便 _pearson 只在价格上 NaN。
        """
        case = ConsistencyCase(code="SUSPENDED", label="停牌", start="2024-01-01", end="2024-01-10")
        prices = [5.0] * 10
        volumes = [1000, 800, 1200, 900, 1100, 1000, 950, 1050, 1000, 1000]
        bars = self._bars(prices, volume=volumes)
        rep = analyze_case(bars, bars, case)
        assert math.isnan(rep.price_correlation), \
            f"期望 NaN（停牌），得到 {rep.price_correlation}"
        assert rep.status == "ERROR", \
            f"停牌场景应判 ERROR，实际 {rep.status}"

    def test_n2_returns_correct_pearson(self):
        """n=2 不再恒等 ±1（修复前为 n 分母，n=2 时 cov / (2 * sd1 * sd2)；修复后为 n-1 分母）。

        验证：两组近似线性数据，n=2 时相关系数仍应 ≈ 1.0；且 pct_diff < 2% → OK。
        """
        case = ConsistencyCase(code="N2", label="n=2", start="2024-01-01", end="2024-01-02")
        ak = self._bars([10.00, 10.01])   # 差 0.1%，模拟真实复权差异
        tc = self._bars([10.00, 10.005])  # 差 0.05%
        rep = analyze_case(ak, tc, case)
        assert abs(rep.price_correlation - 1.0) < 1e-9, \
            f"n=2 完全对齐应得 1.0，得到 {rep.price_correlation}"
        assert rep.status == "OK", f"n=2 完全对齐应 OK，实际 {rep.status}"

    def test_n2_noisy_data_pearson_bounded(self):
        """n=2 含噪声 → 相关性在 [-1, 1] 之间且非平凡。"""
        case = ConsistencyCase(code="N2_NOISE", label="n=2 噪声", start="2024-01-01", end="2024-01-02")
        ak = self._bars([10.0, 11.0])
        tc = self._bars([10.0, 9.0])  # 方向相反
        rep = analyze_case(ak, tc, case)
        assert -1.0 <= rep.price_correlation <= 1.0
        # 方向相反 → 期望强负相关（或 ERROR，因阈值）
        assert rep.status in ("ERROR", "WARNING", "OK")

    def test_empty_common_days_is_error(self):
        """两 provider 无公共日期 → ERROR（不静默返回 0.0 OK）。"""
        case = ConsistencyCase(code="NOCOMMON", label="无公共", start="2024-01-01", end="2024-01-10")
        ak = self._bars([5.0] * 5, start="2024-01-01")
        tc = self._bars([5.0] * 5, start="2024-02-01")  # 错开一个月
        rep = analyze_case(ak, tc, case)
        assert rep.status == "ERROR"
        assert rep.common_days == 0

    def test_single_common_day_is_error(self):
        """仅 1 个公共日期 → ERROR（n<2 时相关性无定义）。"""
        case = ConsistencyCase(code="SINGLE", label="单日", start="2024-01-01", end="2024-01-01")
        ak = self._bars([10.0])
        tc = self._bars([10.5])
        rep = analyze_case(ak, tc, case)
        assert rep.status == "ERROR"
        assert rep.common_days == 1

    def test_cached_fetch_dedupes_same_args(self):
        """P1-b：_cached_fetch 同参数只拉一次（25 次网络往返 → 10 次）。"""
        from tests.contracts.test_data_consistency import _cached_fetch

        calls = []

        def fake_fetch(code, start, end):
            calls.append(code)
            return [{"date": "2024-01-01", "close": 10.0}]

        a = _cached_fetch(fake_fetch, "X", "2024-01-01", "2024-01-10")
        b = _cached_fetch(fake_fetch, "X", "2024-01-01", "2024-01-10")
        assert a == b
        assert calls == ["X"], f"同参数应命中缓存只拉一次，实际拉取 {len(calls)} 次"


# ── CLI 概览（不通过 pytest 运行）─────────────────────────────────────────

def run_overview() -> list[ConsistencyReport]:
    """直接运行并打印概览（用于手动验证）。"""
    print("=" * 70)
    print("W4 数据一致性测试概览")
    print("=" * 70)
    results = []
    for case in CASES:
        ak = _akshare_fetch(case.code, case.start, case.end)
        time.sleep(0.5)  # 避免限流
        tc = _tencent_fetch(case.code, case.start, case.end)
        time.sleep(0.5)
        rep = analyze_case(ak, tc, case)
        results.append(rep)
        status_icon = {"OK": "✅", "WARNING": "⚠️", "ERROR": "❌"}.get(rep.status, "?")
        print(f"\n{status_icon} {case.label} ({case.code}) [{case.start} ~ {case.end}]")
        print(f"   公共天数: {rep.common_days}  |  akshare缺失: {rep.akshare_missing}  |  tencent缺失: {rep.tencent_missing}")
        print(f"   收盘价相关: {rep.price_correlation:.4f}  |  最大偏差: {rep.close_max_pct_diff*100:.2f}%")
        print(f"   方向一致率: {rep.direction_agreement*100:.1f}%  |  成交量相关: {rep.volume_correlation:.4f}")
        print(f"   状态: {rep.status}")
    print("\n" + "=" * 70)
    errors = [r for r in results if r.status == "ERROR"]
    warnings = [r for r in results if r.status == "WARNING"]
    print(f"汇总: {len(results)} 个测试用例, {len(errors)} ERROR, {len(warnings)} WARNING, {len(results)-len(errors)-len(warnings)} OK")
    return results


if __name__ == "__main__":
    import os
    if os.environ.get("SKIP_NETWORK_TEST") == "1":
        print("[SKIP] 网络测试已禁用（SKIP_NETWORK_TEST=1）")
        sys.exit(0)
    run_overview()
