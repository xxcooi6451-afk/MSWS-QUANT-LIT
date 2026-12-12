"""M1.6.3 因子数据 provider 实现。

5 个 provider：
  1. AkshareFactorProvider：akshare 公开指数（免费，无需 token）
  2. TushareFactorProvider：tushare 指数/因子接口（需 token，但有降级）
  3. CsvFactorProvider：从 CSV 文件加载（离线）
  4. ManualFactorProvider：手动 dict 输入（用于回测研究）
  5. RandomFactorProvider：GBM 模拟因子（测试/CI 用）

所有 provider 都实现统一接口：
  fetch(factors, start, end) → Dict[date_str → Dict[factor → return]]

设计：
  - 列名对齐：mkt_excess / smb / hml / rmw / cma / mom / rf
  - 缺失因子：返回的 dict 不包含该 key（由 FactorRegistry 过滤）
  - 日期格式：YYYY-MM-DD 字符串
  - 异常类型：复用 S1 的 ProviderError 体系
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import logging
import os
import random
from pathlib import Path
from types import MappingProxyType

from quant.common.settings import get_secret
from quant.data.contract import (
    ProviderDataError,
    ProviderNetworkError,
)

log = logging.getLogger(__name__)


def _dataframe_records(df):
    if df is None or df.empty:
        return []
    return df.to_dict("records")


# ── 基类 ──────────────────────────────────────────────────────────────────

class BaseFactorProvider:
    """因子 provider 基类。"""

    provider_id: str = "base"
    provider_version: str = "1.0.0"

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        raise NotImplementedError


# ── 1. AkshareFactorProvider ──────────────────────────────────────────────

class AkshareFactorProvider(BaseFactorProvider):
    """akshare 公开数据源（免费、无需 token）。

    实际数据源：
      - mkt_excess：上证综指 close_to_close 收益 - 1Y 国债收益率
      - mom：上证综指 12-1 月动量（此实现用最近 20 日收益近似）
      - smb/hml/rmw/cma：暂无 akshare 接口，返回空（让上层 fallback）
      - rf：1Y 国债收益率（此处简化省略）

    注意：akshare 实际接口多变（fund / stock / macro），本实现采用"宽松接口"——
          调用失败时记录 warning 但不抛错，让 fallback 处理。
    """

    provider_id = "akshare_factor"
    provider_version = "1.0.0"

    # 支持的因子（其它因子抛 ProviderDataError 触发 fallback）
    _SUPPORTED_FACTORS = frozenset({"mkt_excess", "mom"})

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        """从 akshare 取因子收益。

        真实环境：调用 akshare.stock_zh_index_daily() 获取指数数据。
        CI 环境（akshare 未装或无网络）：抛 ProviderNetworkError 让 fallback。
        """
        if not factors:
            return {}

        # 检查是否有 akshare 支持的因子
        supported = [f for f in factors if f in self._SUPPORTED_FACTORS]
        if not supported:
            raise ProviderDataError(f"akshare 不支持因子 {factors}")

        try:
            import akshare as ak
        except ImportError as e:
            raise ProviderNetworkError("akshare 未安装", retryable=False) from e

        try:
            # 上证综指 sh000001
            df = ak.stock_zh_index_daily(symbol="sh000001")
        except ImportError as e:
            raise ProviderNetworkError("akshare 未安装", retryable=False) from e
        except Exception as e:
            err_msg = str(e).lower()
            if "connection" in err_msg or "timeout" in err_msg:
                raise ProviderNetworkError(
                    f"akshare 网络错误: {e}", retryable=True,
                ) from e
            raise ProviderDataError(f"akshare 数据错误: {e}") from e

        if df is None or df.empty:
            raise ProviderDataError("akshare 返回空数据")

        # 数值计算已矢量化（上方 pct_change）；结果字典按行组装（iterrows），
        # 3000 行约数毫秒，暂不需要进一步优化（R5 审计修正原不实注释）。
        df["date"] = df["date"].astype(str).str[:10]
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        if df.empty:
            raise ProviderDataError(f"akshare 区间 {start}~{end} 无数据")

        # 按日期排序
        df = df.sort_values("date").reset_index(drop=True)
        # 矢量化日收益率
        df["return"] = df["close"].pct_change()
        # 第一行 NaN 替换为 0
        df["return"] = df["return"].fillna(0.0)

        # 20 日滚动动量（近似）
        if "mom" in factors:
            df["mom"] = df["close"].pct_change(periods=20).fillna(0.0)

        result: dict[str, dict[str, float]] = {}
        for row in _dataframe_records(df):
            d = row["date"]
            entry = {}
            if "mkt_excess" in factors:
                entry["mkt_excess"] = float(row["return"])
            if "mom" in factors:
                entry["mom"] = float(row["mom"])
            if entry:
                result[d] = entry

        if not result:
            raise ProviderDataError(f"akshare 区间 {start}~{end} 无因子数据")
        return result


# ── 2. TushareFactorProvider ───────────────────────────────────────────────

def _require_index_frame(frame):
    if frame is None or frame.empty:
        raise ProviderDataError("tushare 指数数据为空")
    return frame


class TushareFactorProvider(BaseFactorProvider):
    """tushare 数据源（需 token，更精确的因子数据）。

    实际数据：
      - 指数日线（index_daily）
      - 因子库（pro.query()）—— 包含完整的 Fama-French 5 因子
      - 利率数据（shibor / 国债）

    降级：token 不存在 → 抛 ProviderNetworkError 让 fallback
    """

    provider_id = "tushare_factor"
    provider_version = "1.0.0"

    # 支持的因子映射：factor → (tushare ts_code or 'factor_lib_name')
    _SUPPORTED_FACTORS = frozenset({"mkt_excess", "smb", "hml", "rmw", "cma", "mom", "rf"})

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        if not factors:
            return {}

        # 检查 token
        token = get_secret("TUSHARE_TOKEN")
        if not token:
            raise ProviderNetworkError(
                "TUSHARE_TOKEN 未设置，无法使用 tushare 因子", retryable=False,
            )

        try:
            import tushare as ts
        except ImportError as e:
            raise ProviderNetworkError("tushare 未安装", retryable=False) from e

        supported = [f for f in factors if f in self._SUPPORTED_FACTORS]
        if not supported:
            raise ProviderDataError(f"tushare 不支持因子 {factors}")

        result: dict[str, dict[str, float]] = {}
        try:
            pro = ts.pro_api(token)
            # 取 mkt_excess 对应指数（上证综指）
            if "mkt_excess" in factors:
                # start/end 可能为空字符串（取全部）
                kwargs = {"ts_code": "000001.SH"}
                if start:
                    kwargs["start_date"] = start.replace("-", "")
                if end:
                    kwargs["end_date"] = end.replace("-", "")
                df = pro.index_daily(**kwargs)
                df = _require_index_frame(df)
                df = df.sort_values("trade_date").reset_index(drop=True)
                trade_dates = df["trade_date"].astype(str)
                dates_iso = (
                    trade_dates.str[:4] + "-" +
                    trade_dates.str[4:6] + "-" +
                    trade_dates.str[6:8]
                )
                if start:
                    mask = dates_iso >= start
                    df = df.loc[mask].reset_index(drop=True)
                    dates_iso = dates_iso.loc[mask].reset_index(drop=True)
                if end:
                    mask = dates_iso <= end
                    df = df.loc[mask].reset_index(drop=True)
                    dates_iso = dates_iso.loc[mask].reset_index(drop=True)
                returns = (
                    df["close"].astype(float).pct_change().fillna(0.0)
                )
                for date_str, factor_return in zip(dates_iso, returns, strict=False):
                    result.setdefault(date_str, {})["mkt_excess"] = float(
                        factor_return
                    )
            # 其他因子：tushare pro 有专门的因子库接口（此处简化跳过）
        except (ProviderNetworkError, ProviderDataError):
            raise
        except Exception as e:
            raise ProviderNetworkError(f"tushare 错误: {e}", retryable=True) from e

        if not result:
            raise ProviderDataError(f"tushare 区间 {start}~{end} 无数据")
        return result


# ── 3. CsvFactorProvider ──────────────────────────────────────────────────

class CsvFactorProvider(BaseFactorProvider):
    """CSV 文件因子数据（离线 / 研究用）。

    期望的 CSV 格式：
        date,mkt_excess,smb,hml,rmw,cma,mom,rf
        2024-01-02,0.012,0.003,-0.002,0.001,0.000,0.005,0.0002
        ...

    多文件：用通配符（glob），合并到同一 dict。
    """

    provider_id = "csv_factor"
    provider_version = "1.0.0"

    def __init__(self, data_dir: str | None = None):
        self.data_dir = data_dir or os.environ.get(
            "FACTOR_CSV_DIR",
            str(Path.home() / ".cache" / "vibe_trading" / "factors"),
        )

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        data_dir = Path(self.data_dir)
        if not data_dir.exists():
            raise ProviderNetworkError(
                f"CSV 因子目录不存在: {data_dir}", retryable=False,
            )

        result: dict[str, dict[str, float]] = {}
        # 找所有 factor_*.csv 文件
        csv_files = list(data_dir.glob("factor_*.csv"))
        if not csv_files:
            # 尝试 *.csv 通用
            csv_files = list(data_dir.glob("*.csv"))
        if not csv_files:
            raise ProviderDataError(f"目录 {data_dir} 无 CSV 文件")

        for csv_file in csv_files:
            try:
                with csv_file.open(encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        d = row.get("date", "").strip()[:10]
                        if not (start <= d <= end):
                            continue
                        if d not in result:
                            result[d] = {}
                        for f_name in factors:
                            if f_name in row and row[f_name].strip():
                                try:
                                    result[d][f_name] = float(row[f_name])
                                except ValueError:
                                    continue
            except Exception as e:
                log.warning(f"读取 {csv_file} 失败: {e}")
                continue

        if not result:
            raise ProviderDataError(f"CSV 目录中无符合区间的数据: {start} ~ {end}")
        return result


# ── 4. ManualFactorProvider ───────────────────────────────────────────────

class ManualFactorProvider(BaseFactorProvider):
    """手动输入因子数据（用于回测研究 / 单元测试）。

    用法：
        manual = ManualFactorProvider({
            "2024-01-02": {"mkt_excess": 0.012, "smb": 0.003},
            "2024-01-03": {"mkt_excess": -0.005, "smb": 0.001},
        })
    """

    provider_id = "manual_factor"
    provider_version = "1.0.0"

    def __init__(self, data: dict[str, dict[str, float]] | None = None):
        self._data = data or {}

    def set_data(self, data: dict[str, dict[str, float]]) -> None:
        self._data = data

    def add(self, date: str, factor: str, value: float) -> None:
        self._data.setdefault(date, {})[factor] = value

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        result = {}
        for d, row in self._data.items():
            if not (start <= d <= end):
                continue
            row_filtered = {f: float(v) for f, v in row.items() if f in factors}
            if row_filtered:
                result[d] = row_filtered
        # 不抛错：filter 后空 dict 由调用方处理
        return result


# ── 5. RandomFactorProvider ───────────────────────────────────────────────

class RandomFactorProvider(BaseFactorProvider):
    """GBM 模拟因子（CI / 测试用，永远可用）。

    特点：
      - 确定性（基于 seed + date）
      - 因子特征：mkt 有正漂移 + 高波动，smb/hml 中性低波动，rf 稳定小正
    """

    provider_id = "random_factor"
    provider_version = "1.0.0"

    # 因子特征：(annual_drift, daily_volatility)
    _FACTOR_CHARACTERISTICS = {
        "mkt_excess": (0.08, 0.018),  # 市场年化 8% 漂移，1.8% 日波
        "smb": (0.02, 0.008),
        "hml": (0.02, 0.008),
        "rmw": (0.03, 0.007),
        "cma": (0.02, 0.006),
        "mom": (0.05, 0.012),
        "rf": (0.025, 0.0001),  # 无风险利率稳定
    }

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        # 解析日期
        try:
            start_d = datetime.date.fromisoformat(start)
            end_d = datetime.date.fromisoformat(end)
        except ValueError as e:
            raise ProviderDataError(f"日期格式非法: {e}") from e

        result: dict[str, dict[str, float]] = {}
        # 用 start_date 做 seed，让结果可复现
        # 注：hash() 在 Python 不同进程不稳定，改用 SHA256 取前 4 字节
        seed_bytes = hashlib.sha256(start.encode("utf-8")).digest()[:4]
        seed_int = int.from_bytes(seed_bytes, "big")
        rng = random.Random(seed_int)

        cur = start_d
        while cur <= end_d:
            if cur.weekday() < 5:  # 仅工作日
                d_str = cur.isoformat()
                row = {}
                for f in factors:
                    drift, vol = self._FACTOR_CHARACTERISTICS.get(
                        f, (0.0, 0.005),
                    )
                    # 日化：drift / 252，vol / sqrt(252)
                    daily_drift = drift / 252.0
                    daily_vol = vol / (252.0 ** 0.5)
                    # GBM 简化为正态
                    shock = rng.gauss(0, 1)
                    row[f] = daily_drift + daily_vol * shock
                result[d_str] = row
            cur += datetime.timedelta(days=1)

        if not result:
            # 区间内无交易日（如周末）—— 返回空 dict，由调用方处理
            return result
        return result


# ── 因子列名标准化映射 ───────────────────────────────────────────────────

# 不同 provider 的因子列名可能不一致，标准化映射
# 用 MappingProxyType 包装防止外部意外修改

FACTOR_NAME_ALIASES: MappingProxyType = MappingProxyType({
    "mkt_excess": ("mkt_excess", "mkt", "market", "MKT"),
    "smb": ("smb", "SMB", "size"),
    "hml": ("hml", "HML", "value"),
    "rmw": ("rmw", "RMW", "quality"),
    "cma": ("cma", "CMA", "investment"),
    "mom": ("mom", "MOM", "momentum", "umd"),
    "rf": ("rf", "RF", "risk_free", "riskfree"),
})


def normalize_factor_name(name: str) -> str:
    """将各种因子别名标准化为 canonical 名称。"""
    name_lower = name.lower()
    for canonical, aliases in FACTOR_NAME_ALIASES.items():
        # aliases 是 tuple，无 .lower() 链调用；逐项比较
        for a in aliases:
            if name_lower == a.lower():
                return canonical
    return name  # 未知名称原样返回
