"""数据一致性公共层：akshare vs tencent 日线对齐与一致性判定。

被两处消费：
- tests/contracts/test_data_consistency.py（契约护栏）
- deploy/daily_inspection.py（P4-3 每日巡检）

红线：只读网络，不落业务文件。
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import time
from dataclasses import dataclass

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


@dataclass
class ConsistencyCase:
    code: str
    label: str
    start: str
    end: str
    min_days: int = 10


@dataclass
class ConsistencyReport:
    code: str
    label: str
    total_days: int = 0
    common_days: int = 0
    akshare_missing: int = 0
    tencent_missing: int = 0
    price_correlation: float = 0.0
    close_max_abs_diff: float = 0.0
    close_max_pct_diff: float = 0.0
    close_mean_abs_diff: float = 0.0
    direction_agreement: float = 0.0
    volume_correlation: float = 0.0
    status: str = "OK"  # OK / WARNING / ERROR
    error: str = ""     # M-Q4: 异常样本的异常摘要（截断），正常为空

    @staticmethod
    def _num(x: float, nd: int = 4):
        """NaN/Inf → None（严格 JSON 不允许裸 NaN literal）。"""
        try:
            r = round(float(x), nd)
        except (TypeError, ValueError):
            return None
        if r != r or r in (float('inf'), float('-inf')):
            return None
        return r

    def to_dict(self) -> dict:
        return {
            "code": self.code, "label": self.label,
            "total_days": self.total_days, "common_days": self.common_days,
            "missing_akshare": self.akshare_missing,
            "missing_tencent": self.tencent_missing,
            "price_correlation": self._num(self.price_correlation),
            "close_max_abs_diff": self._num(self.close_max_abs_diff),
            "close_max_pct_diff": self._num(self.close_max_pct_diff * 100, 4),
            "close_mean_abs_diff": self._num(self.close_mean_abs_diff),
            "direction_agreement": self._num(self.direction_agreement * 100, 2),
            "volume_correlation": self._num(self.volume_correlation),
            "status": self.status,
            "error": self.error,
        }


def _pearson(r1: list[float], r2: list[float]) -> float:
    """皮尔逊相关系数（Sample Pearson, n-1 分母）。

    M-Q3 fix:
      - 分母改 (n-1)*sd1*sd2，n=2 时不再是恒等于 ±1
      - sd=0 时（常数序列 / 停牌）→ NaN，外部按 ERROR 论处
    """
    n = len(r1)
    if n < 2:
        return float('nan')
    m1 = sum(r1) / n
    m2 = sum(r2) / n
    cov = sum((a - m1) * (b - m2) for a, b in zip(r1, r2, strict=False))
    sd1 = (sum((a - m1) ** 2 for a in r1) / (n - 1)) ** 0.5
    sd2 = (sum((b - m2) ** 2 for b in r2) / (n - 1)) ** 0.5
    if sd1 == 0 or sd2 == 0:
        return float('nan')  # 常数序列（停牌）相关性无定义
    return cov / ((n - 1) * sd1 * sd2)


def _bar_index(bars: list[dict]) -> dict[str, dict]:
    return {b["date"][:10]: b for b in bars}


def _record_date_overlap(
    rep: ConsistencyReport, ak_map: dict[str, dict], tc_map: dict[str, dict]
) -> set[str]:
    ak_dates = set(ak_map)
    tc_dates = set(tc_map)
    common = ak_dates & tc_dates
    rep.common_days = len(common)
    rep.akshare_missing = len(tc_dates - ak_dates)
    rep.tencent_missing = len(ak_dates - tc_dates)
    return common


def _aligned_values(index: dict[str, dict], dates: list[str], field: str) -> list[float]:
    return [float(index[date][field]) for date in dates]


def _close_difference_metrics(
    rep: ConsistencyReport, ak_close: list[float], tc_close: list[float]
) -> None:
    abs_diffs = [abs(ak - tc) for ak, tc in zip(ak_close, tc_close, strict=False)]
    pct_diffs = [
        abs(ak - tc) / max(ak, tc, 1e-9)
        for ak, tc in zip(ak_close, tc_close, strict=False)
    ]
    rep.close_max_abs_diff = max(abs_diffs) if abs_diffs else 0
    rep.close_max_pct_diff = max(pct_diffs) if pct_diffs else 0
    rep.close_mean_abs_diff = sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0


def _returns(close_prices: list[float]) -> list[float]:
    return [
        0.0 if index == 0 else close_prices[index] / close_prices[index - 1] - 1
        for index in range(len(close_prices))
    ]


def _same_direction(left: float, right: float) -> bool:
    return (left > 0 and right > 0) or (left < 0 and right < 0) or (
        left == 0 and right == 0
    )


def _direction_agreement(ak_close: list[float], tc_close: list[float]) -> float:
    ak_returns = _returns(ak_close)
    tc_returns = _returns(tc_close)
    pairs = list(zip(ak_returns[1:], tc_returns[1:], strict=False))
    if not pairs:
        return 0.0
    return sum(_same_direction(left, right) for left, right in pairs) / len(pairs)


def _consistency_status(
    price_correlation: float, max_pct_diff: float, price_tol: float | None
) -> str:
    if price_correlation < 0.90:
        return "ERROR"
    if price_correlation < 0.95 or (
        price_tol is not None and max_pct_diff > price_tol
    ):
        return "WARNING"
    return "OK"


def analyze_case(ak_bars: list[dict], tc_bars: list[dict],
                 case: ConsistencyCase,
                 price_tol: float | None = 0.02) -> ConsistencyReport:
    """对比分析两个 provider 的数据一致性。

    price_tol=None 时跳过价格绝对差降级项，仅以相关性和方向一致率判定。
    """
    rep = ConsistencyReport(code=case.code, label=case.label)
    ak_map = _bar_index(ak_bars)
    tc_map = _bar_index(tc_bars)
    common = _record_date_overlap(rep, ak_map, tc_map)

    if len(common) < 2:
        rep.status = "ERROR"
        return rep

    sorted_common = sorted(common)
    ak_close = _aligned_values(ak_map, sorted_common, "close")
    tc_close = _aligned_values(tc_map, sorted_common, "close")
    ak_vol = _aligned_values(ak_map, sorted_common, "volume")
    tc_vol = _aligned_values(tc_map, sorted_common, "volume")

    price_correlation = _pearson(ak_close, tc_close)
    rep.price_correlation = price_correlation
    if math.isnan(price_correlation):
        rep.status = "ERROR"
        return rep

    _close_difference_metrics(rep, ak_close, tc_close)
    volume_correlation = _pearson(ak_vol, tc_vol)
    rep.volume_correlation = 0.0 if math.isnan(volume_correlation) else volume_correlation
    rep.direction_agreement = _direction_agreement(ak_close, tc_close)
    rep.status = _consistency_status(
        price_correlation, rep.close_max_pct_diff, price_tol
    )
    return rep


def akshare_fetch(code: str, start: str, end: str,
                  retries: int = 2) -> list[dict]:
    """akshare 抓取（任一环节失败返回 []，绝不抛；瞬时断连重试 retries 次）。"""
    for attempt in range(1 + retries):
        try:
            return _akshare_fetch_once(code, start, end)
        except Exception:
            if attempt >= retries:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def _akshare_fetch_once(code: str, start: str, end: str) -> list[dict]:
    from deploy.akshare_guard import ak  # 经守卫:限流/缓存/断路器
    pure = code[2:] if len(code) > 6 and code[:2] in ("sh", "sz", "bj") else code
    df = ak.stock_zh_a_hist(
        symbol=pure, period="daily",
        start_date=start.replace("-", ""), end_date=end.replace("-", ""),
        adjust="qfq",
    )
    if df is None or len(df) == 0:
        return []
    out = []
    for row in df.to_dict("records"):
        with contextlib.suppress(KeyError, ValueError, TypeError):
            out.append({
                "date": str(row["日期"])[:10],
                "open": float(row["开盘"]),
                "close": float(row["收盘"]),
                "high": float(row["最高"]),
                "low": float(row["最低"]),
                "volume": float(row["成交量"]),
            })
    return out


def tencent_fetch(code: str, start: str, end: str) -> list[dict]:
    """tencent 抓取（经 deploy.core，失败返回 []，绝不抛）。"""
    try:
        from deploy.core import tencent_klines
        bars = tencent_klines(code, start, end)
        return [{"date": b["date"][:10], "open": b["open"], "close": b["close"],
                 "high": b["high"], "low": b["low"], "volume": b["volume"]}
                for b in bars]
    except Exception:
        return []


def rds_fetch(code: str, start: str, end: str, provider=None) -> list[dict]:
    """RDS 中继抓取(对照源;任一环节失败返回 [],绝不抛)。

    provider 可注入(测试合成数据用);默认惰性构造 RdsProvider——
    不可用时(未配 key/无网络)返回 [],巡检按缺数据如实判 ERROR。
    """
    try:
        if provider is None:
            from quant.data.provider import build_rds_providers
            for p in build_rds_providers().values():
                if p.is_available():
                    provider = p
                    break
        if provider is None or not provider.is_available():
            return []
        # 对照 tencent 原始价,必须不复权;否则 qfq 前复权系统性价差(实测 2.25%)
        result = provider.fetch(code, start, end, period="1d", adjust="none")
        bars = result.bars if hasattr(result, "bars") else result  # ProviderResult|list
        return [{"date": b["date"][:10], "open": b["open"], "close": b["close"],
                 "high": b["high"], "low": b["low"], "volume": b["volume"]}
                for b in bars]
    except Exception:
        return []


def inspect_case(case: ConsistencyCase, fetch_ak=None, fetch_tc=None,
                 sleep_s: float = 0.5,
                 price_tol: float | None = 0.02) -> ConsistencyReport:
    """单标的完整抓取+判定；fetch_* 可注入（测试合成数据用）。
    price_tol 透传 analyze_case;RDS 对照例传 None 只看收益率口径。"""
    fa = fetch_ak or akshare_fetch
    ft = fetch_tc or tencent_fetch
    ak = fa(case.code, case.start, case.end)
    if sleep_s:
        time.sleep(sleep_s)
    tc = ft(case.code, case.start, case.end)
    return analyze_case(ak, tc, case, price_tol=price_tol)
