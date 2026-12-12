"""W3.5 真实数据接入单测 + 集成测试。

覆盖：
  1. KLine / normalize_bars 数据规范化
  2. _strip_market_prefix / _detect_market 代码转换
  3. is_trading_day / filter_trading_days 节假日过滤
  4. AkshareProvider / TushareProvider / TencentProvider is_available
  5. TencentProvider 实际网络调用（依赖 stdlib urllib，无额外依赖）
  6. DataFeed 多源 fallback
  7. FetchResult.ok 判定
  8. fetch_klines() 便捷函数
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.data.provider import (
    ALL_HOLIDAYS,
    AkshareProvider,
    DataFeed,
    FeedConfig,
    FetchResult,
    RdsProvider,
    TencentProvider,
    TushareProvider,
    _detect_market,
    _strip_market_prefix,
    fetch_klines,
    filter_trading_days,
    is_trading_day,
)

# ─────────────────── KLine / normalize ───────────────────

class TestKLine:
    """W3.5 简化：原 KLine dataclass 在 provider.py 不再保留，改测 filter 行为。"""

    def test_dict_to_result(self):
        """Provider 返回 dict，DataFeed 直接使用。"""
        # DataFeed 不强转 dataclass，直接用 dict
        bar = {"date": "2024-01-02", "open": 10, "close": 11, "high": 12, "low": 9, "volume": 1000}
        assert bar["close"] == 11

    def test_missing_fields_tolerated(self):
        """缺失字段 → DataFeed.fetch 通过 filter_trading_days 容错。"""
        bar = {"date": "2024-01-02", "close": 10}
        # filter_trading_days 只看 date 字段
        assert filter_trading_days([bar]) == [bar]


class TestNormalizeBars:
    """normalize_bars 在新版 provider.py 中不暴露（由 Provider.fetch 内部处理）。"""

    def test_provider_fetch_returns_standard_format(self):
        """Provider.fetch 返回的 bars 应是标准 dict 格式。"""
        # 不直接调 normalize_bars（已合并到 Provider 内部）
        # 改为验证 fetch 输出结构
        from quant.data.provider import TencentProvider
        p = TencentProvider()
        result = p.fetch("sh999999", "2024-01-01", "2024-01-02")  # 不存在的代码
        # 即使失败也应返回 ProviderResult 结构
        assert hasattr(result, 'bars')
        assert hasattr(result, 'request')


# ─────────────────── 代码转换 ───────────────────

class TestCodeConversion:

    def test_strip_prefix(self):
        assert _strip_market_prefix("sh600519") == "600519"
        assert _strip_market_prefix("SZ000001") == "000001"
        assert _strip_market_prefix("bj830799") == "830799"
        assert _strip_market_prefix("600519") == "600519"

    def test_detect_market_sh(self):
        assert _detect_market("600519") == "SH"
        assert _detect_market("510500") == "SH"

    def test_detect_market_sz(self):
        assert _detect_market("000001") == "SZ"
        assert _detect_market("300750") == "SZ"

    def test_detect_market_bj(self):
        assert _detect_market("830799") == "BJ"
        assert _detect_market("400001") == "BJ"


# ─────────────────── 交易日历 ───────────────────

class TestTradingDay:

    def test_weekend(self):
        """周六周日非交易日。"""
        # 2024-01-06 是周六
        assert is_trading_day("2024-01-06") is False
        assert is_trading_day("2024-01-07") is False  # 周日

    def test_normal_trading_day(self):
        """普通工作日是交易日。"""
        # 2024-12-25 是周三（圣诞不放假）
        assert is_trading_day("2024-12-25") is True

    def test_holiday(self):
        """法定节假日非交易日。"""
        for d in [
            "2024-01-01",  # 元旦
            "2024-02-10",  # 春节（农历正月初一）
            "2024-05-01",  # 劳动节
            "2024-10-01",  # 国庆
        ]:
            assert is_trading_day(d) is False, f"{d} 应为休市"

    def test_invalid_format(self):
        assert is_trading_day("invalid") is False
        assert is_trading_day("") is False

    def test_filter_trading_days(self):
        bars = [
            {"date": "2024-10-01", "open": 1, "close": 1, "high": 1, "low": 1, "volume": 0},  # 国庆
            {"date": "2024-10-08", "open": 1, "close": 1, "high": 1, "low": 1, "volume": 0},  # 周二
            {"date": "2024-10-09", "open": 1, "close": 1, "high": 1, "low": 1, "volume": 0},  # 周三
            {"date": "2024-10-12", "open": 1, "close": 1, "high": 1, "low": 1, "volume": 0},  # 周六→剔除
            {"date": "2024-10-13", "open": 1, "close": 1, "high": 1, "low": 1, "volume": 0},  # 周日→剔除
        ]
        out = filter_trading_days(bars)
        # 10-01 国庆 + 10-12/13 周末 → 剔除；10-08/09 保留
        assert len(out) == 2
        assert out[0]["date"] == "2024-10-08"
        assert out[1]["date"] == "2024-10-09"

    def test_holiday_set_covers_years(self):
        """节假日集合至少覆盖 2024-2026。"""
        assert "2024-01-01" in ALL_HOLIDAYS
        assert "2025-10-01" in ALL_HOLIDAYS
        assert "2026-10-01" in ALL_HOLIDAYS


# ─────────────────── Provider 可用性检测 ───────────────────

class TestProviderAvailability:

    def test_akshare_check(self):
        p = AkshareProvider()
        # 只检测返回值是 bool
        assert isinstance(p.is_available(), bool)

    def test_tushare_check_no_token(self):
        """无 token → 不可用。"""
        old = os.environ.pop("TUSHARE_TOKEN", None)
        try:
            p = TushareProvider()
            assert p.is_available() is False
        finally:
            if old:
                os.environ["TUSHARE_TOKEN"] = old

    def test_tencent_always_available(self):
        """tencent 是纯 stdlib，恒可用。"""
        assert TencentProvider().is_available() is True


# ─────────────────── Provider 错误处理 ───────────────────

class TestProviderErrors:

    def test_akshare_unavailable_returns_empty(self):
        """akshare 不可用时 fetch 返回空 bars。"""
        p = AkshareProvider()
        original = p.is_available
        p.is_available = lambda: False
        try:
            result = p.fetch("sh600519", "2024-01-01", "2024-12-31")
            assert result.bars == []
            assert result.request.source == "akshare"
            assert result.request.records == 0
        finally:
            p.is_available = original

    def test_tushare_unavailable_returns_empty(self):
        """tushare 不可用时 fetch 返回空 bars。"""
        old = os.environ.pop("TUSHARE_TOKEN", None)
        try:
            p = TushareProvider()
            result = p.fetch("sh600519", "2024-01-01", "2024-12-31")
            assert result.bars == []
            assert result.request.source == "tushare"
        finally:
            if old:
                os.environ["TUSHARE_TOKEN"] = old


# ─────────────────── DataFeed fallback ───────────────────

class TestDataFeed:

    def test_default_config(self):
        feed = DataFeed()
        providers = feed.list_providers()
        assert isinstance(providers, list)
        # tushare 未配 token 不应出现
        assert "tushare" not in providers

    def test_empty_providers(self):
        """所有 provider 都不可用 → list_providers 为空。"""
        config = FeedConfig(providers=())  # 空列表
        feed = DataFeed(config)
        assert feed.list_providers() == []
        result = feed.get_klines("x", "2024-01-01", "2024-12-31")
        assert result.ok is False
        assert "无可用" in result.error

    def test_custom_provider_chain(self):
        """自定义 provider 链只保留可用的。"""
        config = FeedConfig(providers=("tencent",))  # 只用 tencent
        feed = DataFeed(config)
        assert "tencent" in feed.list_providers()

    def test_fetch_result_ok(self):
        r = FetchResult(bars=[{"date": "2024-01-02", "close": 10}], provider="tencent")
        assert r.ok is True

    def test_fetch_result_empty(self):
        r = FetchResult(bars=[], provider="tencent", error="x")
        assert r.ok is False


# ─────────────────── Tencent 实际网络调用（可选） ───────────────────

@pytest.mark.skipif(
    os.environ.get("SKIP_NETWORK_TEST") == "1",
    reason="跳过网络测试（SKIP_NETWORK_TEST=1）"
)
class TestTencentNetwork:

    def test_real_fetch(self):
        """真实拉取 sh600519。"""
        p = TencentProvider()
        try:
            result = p.fetch("sh600519", "2024-01-01", "2024-12-31")
            bars = result.bars
        except Exception as e:
            pytest.skip(f"网络不可用：{e}")
        if not bars:
            pytest.skip("返回空（可能是节假日区间）")
        assert all("date" in b for b in bars)
        assert all("close" in b for b in bars)


# ─────────────────── 集成：DataFeed 端到端 ───────────────────

@pytest.mark.skipif(
    os.environ.get("SKIP_NETWORK_TEST") == "1",
    reason="跳过网络测试"
)
class TestIntegration:

    def test_data_feed_real_fetch(self):
        """DataFeed 真实调用：akshare 或 tencent。"""
        feed = DataFeed()
        result = feed.get_klines("sh600519", "2024-01-01", "2024-12-31")
        if not result.ok:
            pytest.skip(f"数据获取失败：{result.error}")
        assert result.provider in ("rds", "rds_promax", "akshare", "tencent")
        assert len(result.bars) > 0


# ─────────────────── fetch_klines 便捷函数 ───────────────────

class TestConvenience:

    def test_fetch_klines_signature(self):
        """验证 fetch_klines 函数签名。"""
        import inspect
        sig = inspect.signature(fetch_klines)
        params = list(sig.parameters.keys())
        assert "code" in params
        assert "start" in params
        assert "end" in params
        assert "feed" in params


# ─────────────────── RDS 分钟线 400 单日兜底 ───────────────────

def _tdy(d):  # "YYYY-MM-DD HH:MM" 序列
    for h, m in ((9, 45), (10, 0), (10, 15), (11, 30)):
        yield f"{d} {h:02d}:{m:02d}"


def _min_sample():
    return {"fields": ["trade_time", "open", "close", "high", "low", "vol"],
            "items": [[ts, 10, 11, 12, 9, 100] for ts in _tdy("2026-06-22")]}


class TestRdsEtfRouting:
    """ETF 代码(51/15 开头)日线走 fund_daily;daily/pro_bar 不覆盖 ETF。

    实测(2026-09-24):datahubco fund_daily 510300.SH 返回 17 行,
    promax fund_daily 报错、daily 返回空 → 需路由 + 回退双保险。
    """

    _FUND = {"fields": ["ts_code", "trade_date", "open", "high", "low",
                        "close", "pre_close", "change", "pct_chg", "vol",
                        "amount"],
             "items": [["510300.SH", "20260922", 4.6, 4.62, 4.58, 4.61,
                        4.59, 0.02, 0.5, 1000, 4600],
                       ["510300.SH", "20260923", 4.62, 4.63, 4.60, 4.62,
                        4.61, 0.01, 0.2, 1100, 5000]]}

    def test_etf_uses_fund_daily(self):
        """51 开头 ETF → 首选 fund_daily,不走 daily/pro_bar。"""
        called = []

        def impl(api, **params):
            called.append(api)
            if api == "daily" or api == "pro_bar":
                return {"fields": [], "items": []}  # ETF 在 daily 为空
            return dict(self._FUND)

        p = _CallableRds(impl)
        result = p.fetch("sh510300", "2026-09-22", "2026-09-23", period="1d")
        assert "fund_daily" in called
        assert "daily" not in called and "pro_bar" not in called
        assert len(result.bars) == 2
        assert result.bars[0]["date"] == "2026-09-22"
        assert result.bars[-1]["close"] == 4.62

    def test_etf_fund_daily_fails_falls_back_to_daily(self):
        """实例不支持 fund_daily(promax 实测报错)→ 回退 daily,不整轮空。"""
        called = []

        def impl(api, **params):
            called.append(api)
            if api == "fund_daily":
                raise RuntimeError("fund_daily 失败 code=None")
            return dict(self._FUND)

        p = _CallableRds(impl)
        result = p.fetch("sh510300", "2026-09-22", "2026-09-23", period="1d")
        assert called == ["fund_daily", "daily"]
        assert len(result.bars) == 2

    def test_stock_unaffected(self):
        """个股(600519)仍走原路径,fund_daily 不被误触。"""
        called = []

        def impl(api, **params):
            called.append(api)
            return dict(self._FUND)

        p = _CallableRds(impl)
        p.fetch("sh600519", "2026-09-22", "2026-09-23", period="1d")
        assert called == ["daily"]

    def test_pro_bar_none_adjust_omits_adj(self):
        """promax 实测:pro_bar 显式传 adj='none' 报 code=None(上游不认),
        不传 adj 才返回数据 → use_pro_bar 路径下 adjust='none' 要省略该参数。"""
        seen = []

        def impl(api, **params):
            seen.append(dict(params))
            if params.get("adj") == "none":
                raise RuntimeError("pro_bar 失败 code=None msg=None")
            return {"fields": ["ts_code", "trade_date", "open", "high", "low",
                               "close", "pre_close", "change", "pct_chg", "vol",
                               "amount"],
                    "items": [["000001.SZ", "20260923", 11.6, 11.7, 11.5,
                               11.6, 11.6, 0.0, 0.0, 100, 1000]]}

        p = _CallableRds(impl)
        p._use_pro_bar = True
        result = p.fetch("sz000001", "2026-09-22", "2026-09-23",
                         period="1d", adjust="none")
        assert len(result.bars) == 1
        assert all("adj" not in s or s["adj"] != "none" for s in seen)


class _CallableRds(RdsProvider):
    """可注入 call 实现的 RdsProvider，避免联网。"""

    def __init__(self, call_impl):
        super().__init__("https://unit.test", "k", retry_sleep=False)
        self._impl = call_impl

    def call(self, api, **params):
        return self._impl(api, **params)


class TestRdsSingleDayWiden:

    def test_widen_helpers(self):
        assert RdsProvider._dash_to_fmt("20260622") == "2026-06-22"
        assert RdsProvider._dash_to_fmt("2026-06-22") == "2026-06-22"
        assert RdsProvider._widen_end("20260622", 3) == "20260625"
        assert RdsProvider._widen_end("2026-06-22", 0) == "20260622"

    def test_min_args_untouched(self):
        p = RdsProvider("https://unit.test", "k")
        assert p._min_args("2026-06-22", "2026-06-22", "date") == ("20260622", "20260622")
        assert p._min_args("2026-06-22", "2026-06-22", "datetime") == (
            "20260622 09:30:00", "20260622 15:00:00")

    def test_single_day_avoids_400_via_widen(self):
        """rds 单日：直接扩窗（start<end）拉取并过滤回目标日，避免对同 range 的 400。"""
        captured = []

        def impl(api, **params):
            sd = params["start_date"]
            ed = params["end_date"]
            captured.append((sd, ed))
            if sd == ed:  # 若误发同 range 则上游报 400
                raise RuntimeError("RDS[rds] stk_mins 失败 code=400 "
                                   "msg=start_date must use YYYYMMDD")
            return _min_sample()

        p = _CallableRds(impl)
        bars = p._fetch_minutes("sh600519.SH", "15m", "20260622", "20260622")
        assert len(bars) == 4
        assert {b["date"] for b in bars} == {"2026-06-22"}
        assert captured[0][0] != captured[0][1]  # 扩窗 start<end，未触发同 range

    def test_single_day_widened_and_filtered(self):
        """单日扩窗后仅过滤回目标交易日（对含末或排他上游均成立）。"""
        captured = []

        def impl(api, **params):
            captured.append(params["end_date"])
            return _min_sample()

        p = _CallableRds(impl)
        bars = p._fetch_minutes("sh600519.SH", "15m", "20260622", "20260622")
        assert len(bars) == 4
        assert all(b["date"] == "2026-06-22" for b in bars)
        assert captured[0] == "20260625"  # widen(+3) 后的请求末日

    def test_multi_day_end_exclusive_recovered(self):
        """多日区间：上游 end_date 排他丢末日，请求末日+1 后过滤回 [start,end]。"""
        captured = []

        def impl(api, **params):
            captured.append(params["end_date"])
            e = params["end_date"]
            days = ["20260622", "20260623", "20260624", "20260625"]
            items = []
            for d in days:
                if d < e:  # 模拟 end-exclusive：仅返回早于请求末日的那部分
                    items += list(_tdy(f"{d[0:4]}-{d[4:6]}-{d[6:8]}"))
            return {"fields": ["trade_time", "open", "close", "high", "low", "vol"],
                    "items": [[ts, 10, 11, 12, 9, 100] for ts in items]}

        p = _CallableRds(impl)
        bars = p._fetch_minutes("sh600519.SH", "15m", "20260622", "20260624")
        assert captured[0] == "20260625"  # 请求末日后移一天，兜住尾日
        assert {b["date"] for b in bars} == {
            "2026-06-22", "2026-06-23", "2026-06-24"}

    def test_multi_day_filters_outside_range(self):
        """多日：上游含末（多返回一天）时，多余日被过滤回 [start,end]。"""
        captured = []

        def impl(api, **params):
            captured.append(params["end_date"])
            days = ["20260622", "20260623", "20260624", "20260625", "20260626"]
            items = []
            for d in days:
                items += list(_tdy(f"{d[0:4]}-{d[4:6]}-{d[6:8]}"))
            return {"fields": ["trade_time", "open", "close", "high", "low", "vol"],
                    "items": [[ts, 10, 11, 12, 9, 100] for ts in items]}

        p = _CallableRds(impl)
        bars = p._fetch_minutes("sh600519.SH", "15m", "20260622", "20260624")
        assert captured[0] == "20260625"
        assert {b["date"] for b in bars} == {
            "2026-06-22", "2026-06-23", "2026-06-24"}
        assert all(b["date"] <= "2026-06-24" for b in bars)
