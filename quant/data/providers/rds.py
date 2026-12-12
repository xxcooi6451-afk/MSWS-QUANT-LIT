"""Tushare RDS relay provider."""

from __future__ import annotations

import os
from typing import Any, TypedDict, cast
from urllib.parse import urlparse

from quant.common.settings import get_secret

from ..bars import is_intraday, normalize_bar_datetime, validate_granularity
from .base import DataProvider, ProviderRequest, ProviderResult, log
from .calendar import _detect_market, _is_fund, _strip_market_prefix

# ── RDS（tushare 代理）Provider（新增数据源） ─────────────────────────────

Bar = dict[str, Any]


class RdsConfig(TypedDict):
    base_url: str
    api_key: str
    verify: bool
    min_time_mode: str
    use_pro_bar: bool

class RdsProvider(DataProvider):
    """tushare 代理(RDS)数据源。

    通过 HTTP/HTTPS 代理访问 tushare pro 接口，无需安装 tushare SDK 或积分。
      GET {base_url}/{api}?{params}
      Header: X-API-Key: {api_key}
    响应结构（与 tushare pro HTTP 一致）: {code, msg, data: {fields, items}}

    以 name 区分实例（如 rds / rds_promax），实现"一套代码、多实例"。
    """

    _DEFAULT_TIMEOUT = 30.0
    # 分钟线自适应重试间的最小等待（秒），缓解上游 202 抖动
    _MIN_RETRY_SLEEP = 0.5

    # 系统粒度 → tushare stk_mins 的 freq 取值
    _MIN_FREQ = {"5m": "5min", "15m": "15min", "30m": "30min", "60m": "60min"}

    def __init__(self, base_url: str, api_key: str, *,
                 name: str = "rds", verify: bool = True,
                 min_interval_sec: float = 0.0,
                 min_time_mode: str = "date", use_pro_bar: bool = False,
                 retry_sleep: bool = True):
        super().__init__(min_interval_sec=min_interval_sec)
        self._base_url = (base_url or "").rstrip("/")
        self._api_key = api_key or ""
        self._name = name or "rds"
        self._verify = bool(verify)
        if urlparse(self._base_url).scheme != "https":
            raise ValueError("RDS_BASE_URL must use HTTPS")
        # 分钟接口 stk_mins 的日期入参形态：
        #   "date"      → 传 YYYYMMDD（如 datahubco）
        #   "datetime"  → 传 "YYYY-MM-DD HH:MM:SS"（如 promax）
        self._min_time_mode = min_time_mode or "date"
        self._use_pro_bar = bool(use_pro_bar)
        self._retry_sleep = bool(retry_sleep)
        try:
            import urllib3
            urllib3.disable_warnings()
        except Exception:
            pass

    @property
    def provider_id(self) -> str:
        return self._name

    @property
    def provider_version(self) -> str:
        return f"RDS tushare-pro @{self._base_url}"

    def is_available(self) -> bool:
        if not (self._base_url and self._api_key):
            return False
        try:
            import requests  # noqa: F401
        except ImportError:
            return False
        else:
            return True

    def call(self, api: str, **params: object) -> dict[str, Any]:
        """调用任意 tushare 接口（stock_basic/daily/trade_cal...），返回标准化 data。"""
        import requests
        r = requests.get(
            f"{self._base_url}/{api}",
            params=params,
            headers={"X-API-Key": self._api_key},
            verify=self._verify,
            timeout=self._DEFAULT_TIMEOUT,
        )
        d = r.json()
        if d.get("code") != 0:
            raise RuntimeError(
                f"RDS[{self._name}] {api} 失败 code={d.get('code')} msg={d.get('msg')}"
            )
        payload = d.get("data") or {}
        return cast("dict[str, Any]", payload)

    def _to_bars(self, data: dict[str, Any]) -> list[Bar]:
        fields = list(data.get("fields", []))
        items = list(data.get("items", []))
        idx = {str(field): i for i, field in enumerate(fields)}
        bars: list[Bar] = []
        for row in items:
            try:
                raw_date = str(row[idx["trade_date"]])[:10]
                if len(raw_date) == 8 and raw_date.isdigit():
                    date = f"{raw_date[0:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                else:
                    date = raw_date
                bars.append({
                    "date": date,
                    "open": float(row[idx["open"]]),
                    "close": float(row[idx["close"]]),
                    "high": float(row[idx["high"]]),
                    "low": float(row[idx["low"]]),
                    "volume": float(row[idx["vol"]]) * 100,
                })
            except (KeyError, IndexError, ValueError, TypeError):
                pass
        return bars

    def _to_min_bars(self, data: dict[str, Any]) -> list[Bar]:
        fields = list(data.get("fields", []))
        items = list(data.get("items", []))
        idx = {str(field): i for i, field in enumerate(fields)}
        bars: list[Bar] = []
        for row in items:
            try:
                dt = normalize_bar_datetime(str(row[idx["trade_time"]]))
                bars.append({
                    "date": dt[:10],
                    "datetime": dt,
                    "open": float(row[idx["open"]]),
                    "close": float(row[idx["close"]]),
                    "high": float(row[idx["high"]]),
                    "low": float(row[idx["low"]]),
                    "volume": float(row[idx["vol"]]) * 100,
                })
            except (KeyError, IndexError, ValueError, TypeError):
                pass
        return bars

    def _min_args(self, start: str, end: str, mode: str) -> tuple[str, str]:
        # 不同 RDS 实例对 stk_mins 的日期入参形态不同：
        #   "date"      → YYYYMMDD（如 datahubco）
        #   "datetime"  → "YYYYMMDD HH:MM:SS"（如 promax，注意无横线）
        sd = start.replace("-", "")
        ed = end.replace("-", "")
        if mode == "datetime":
            return f"{sd} 09:30:00", f"{ed} 15:00:00"
        return sd, ed

    @staticmethod
    def _dash_to_fmt(date_str: str) -> str:
        """把 YYYYMMDD 或 YYYY-MM-DD 归一为 YYYY-MM-DD（与分钟 bar 的 date 字段对齐）。"""
        d = str(date_str).replace("-", "")
        return f"{d[0:4]}-{d[4:6]}-{d[6:8]}"

    @staticmethod
    def _widen_end(start: str, days: int = 3) -> str:
        """把窗口结束日向后平移 days 天（YYYYMMDD），使 start<end，避开上游
        stk_mins 对"单日裸 range（start==end）"的 400 拒绝。"""
        from datetime import datetime, timedelta
        base = datetime.strptime(str(start).replace("-", ""), "%Y%m%d")
        return (base + timedelta(days=days)).strftime("%Y%m%d")

    def _fetch_minutes(self, ts_code: str, period: str, start: str, end: str) -> list[Bar]:
        """分钟线：date/datetime 双格式自适应重试 + 扩窗兜底。

        上游行为契约（与 quant/data/README.md「上游行为契约」保持单一信源，
        改动前先对照）：

        1) 单日区间（start==end，如交叉抽查逐日拉取）：rds(datahubco) 会以
           "start_date must use YYYYMMDD" 误报 400，实为该源拒绝"单日裸 range"。
           约定：单日一律先扩窗成 start<end 再拉（_widen_end(start, +3)），并
           原地过滤回目标交易日，从根上避开同区间请求——对含末端上游（如
           promax）也只是多取几天再裁剪，结果不受影响。
        2) 多日区间（start<end）：该源 stk_mins 的 end_date 实为"排他"，会把
           请求窗口的最后一天丢弃（如 06-23~06-24 只回 06-23）。约定：请求
           结束日向后移 1 天（_widen_end(end, 1)）再拉，返回后按 [start, end]
           过滤，兜住尾日。

        两种形态（date/datetime）先按实例首选拉取，失败/空数据再换另一形态
        试一次，应对上游偶发 202 抖动。
        """
        preferred = self._min_time_mode
        alternate = "datetime" if preferred == "date" else "date"
        last_err: Exception | None = None

        def _attempt(mode: str, s: str, e: str) -> tuple[list[Bar] | None, Exception | None]:
            nonlocal last_err
            sd, ed = self._min_args(s, e, mode)
            try:
                data = self.call(
                    "stk_mins",
                    ts_code=ts_code,
                    freq=self._MIN_FREQ[period],
                    start_date=sd,
                    end_date=ed,
                )
                bars = self._to_min_bars(data)
            except Exception as ex:
                log.debug("[%s] stk_mins %s 形态失败: %s", self._name, mode, ex)
                self._sleep_retry()
                return None, ex
            else:
                return bars, None

        if start != end:
            # 部分上游（如 datahubco rds 的 date 形态）对 stk_mins 的 end_date
            # 采用"排他"语义，会把请求窗口的最后一天一并丢弃（例如 06-23~06-24
            # 只回 06-23、06-17~06-19 只回 06-17/06-18）。把请求结束日向后移
            # 1 天，取回后再过滤回 [start, end]，即可兜住尾日；对末日期含内
            # 的上游（如 promax）也只是多取一天再做裁剪，结果不受影响。
            req_end = self._widen_end(end, 1)
            lo = self._dash_to_fmt(start)
            hi = self._dash_to_fmt(end)
            for mode in (preferred, alternate):
                bars, err = _attempt(mode, start, req_end)
                if bars:
                    return [b for b in bars if lo <= b.get("date", "") <= hi]
                if err:
                    last_err = err
            if last_err:
                log.warning("[%s] stk_mins 全部尝试失败: %s", self._name, last_err)
            return []

        # 单日窗口兜底：扩窗拉取后过滤回目标交易日
        wanted = self._dash_to_fmt(start)
        for mode in (preferred, alternate):
            bars, err = _attempt(mode, start, self._widen_end(end))
            if bars:
                return [b for b in bars if b.get("date") == wanted]
            if err:
                last_err = err
        log.warning("[%s] stk_mins 全部尝试失败: %s", self._name,
                    last_err or "空数据")
        return []

    def _sleep_retry(self) -> None:
        if self._MIN_RETRY_SLEEP and self._retry_sleep:
            import time
            time.sleep(self._MIN_RETRY_SLEEP)

    def _unavailable_result(
        self, code: str, start: str, end: str, request_time: str
    ) -> ProviderResult:
        from ...db import now_shanghai

        return self._build_result(
            code, start, end, [], request_time, now_shanghai()
        )

    def _build_result(
        self,
        code: str,
        start: str,
        end: str,
        bars: list[Bar],
        request_time: str,
        response_time: str,
    ) -> ProviderResult:
        return ProviderResult(
            bars=bars,
            request=ProviderRequest(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                request_time=request_time,
                response_time=response_time,
                coverage=f"{code} {start}~{end}",
                source=self._name,
                records=len(bars),
            ),
        )

    def _symbol_parts(self, code: str) -> tuple[str, str]:
        pure = _strip_market_prefix(code)
        market = _detect_market(pure)
        return pure, f"{pure}.{market}"

    def _daily_bars(
        self, ts_code: str, start: str, end: str, adjust: str
    ) -> list[Bar]:
        data = self.call(
            "daily",
            ts_code=ts_code,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adj=adjust,
        )
        return self._to_bars(data)

    def _fund_bars(
        self, ts_code: str, start: str, end: str, adjust: str
    ) -> list[Bar]:
        try:
            data = self.call(
                "fund_daily",
                ts_code=ts_code,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
            )
            return self._to_bars(data)
        except Exception:
            return self._daily_bars(ts_code, start, end, adjust)

    def _pro_bar_bars(
        self, ts_code: str, start: str, end: str, adjust: str
    ) -> list[Bar]:
        params = {
            "ts_code": ts_code,
            "start_date": start.replace("-", ""),
            "end_date": end.replace("-", ""),
            "freq": "D",
        }
        if adjust and adjust != "none":
            params["adj"] = adjust
        return self._to_bars(self.call("pro_bar", **params))

    def _route_bars(
        self, code: str, start: str, end: str, period: str, adjust: str
    ) -> list[Bar]:
        pure, ts_code = self._symbol_parts(code)
        if is_intraday(period):
            return self._fetch_minutes(ts_code, period, start, end)
        if _is_fund(pure):
            return self._fund_bars(ts_code, start, end, adjust)
        if self._use_pro_bar:
            return self._pro_bar_bars(ts_code, start, end, adjust)
        return self._daily_bars(ts_code, start, end, adjust)

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d", adjust: str = "qfq") -> ProviderResult:
        from ...db import now_shanghai

        period = validate_granularity(period)
        self._throttle()
        request_time = now_shanghai()
        if not self.is_available():
            return self._unavailable_result(code, start, end, request_time)

        bars: list[Bar] = []
        try:
            bars = self._route_bars(code, start, end, period, adjust)
        except Exception as exc:
            log.warning("[%s] fetch failed: %s", self._name, exc)
        return self._build_result(
            code, start, end, bars, request_time, now_shanghai()
        )


def default_rds_instances() -> dict[str, RdsConfig]:
    """Build RDS instance configuration from the current environment."""
    # Secure by default: TLS verification enabled unless explicitly disabled.
    # Operators can set RDS_VERIFY_TLS=false for self-signed certificates.
    _verify_tls = os.environ.get("RDS_VERIFY_TLS", "true").lower() in ("true", "1", "yes")
    return {
        "rds": {
            "base_url": os.environ.get(
                "RDS_BASE_URL",
                "https://datahubco.com/app-api/openapi/v1/tushare"),
            "api_key": get_secret("RDS_API_KEY"),
            "verify": _verify_tls,
            # 分钟接口 stk_mins 日期入参：该实例用 YYYYMMDD；且不提供 pro_bar
            "min_time_mode": "date",
            "use_pro_bar": False,
        },
        "rds_promax": {
            "base_url": os.environ.get(
                "RDS_PROMAX_BASE_URL",
                "https://pcd.mobcvb.cn/tushare/pro"),
            "api_key": get_secret("RDS_PROMAX_API_KEY"),
            "verify": _verify_tls,
            # 分钟接口 stk_mins 需 datetime；且提供 pro_bar 复权日线
            "min_time_mode": "datetime",
            "use_pro_bar": True,
        },
    }


def build_rds_providers() -> dict[str, RdsProvider]:
    """返回所有已配置的 RDS Provider 实例（name -> RdsProvider）。"""
    return {
        name: RdsProvider(
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            name=name,
            verify=cfg["verify"],
            min_time_mode=cfg.get("min_time_mode", "date"),
            use_pro_bar=cfg.get("use_pro_bar", False),
        )
        for name, cfg in default_rds_instances().items()
    }
