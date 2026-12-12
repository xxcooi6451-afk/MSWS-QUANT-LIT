"""估值数据 Provider：封装 akshare 等外部数据源的网络调用。"""
from __future__ import annotations

import logging
import re
from typing import Any

import akshare as ak

logger = logging.getLogger(__name__)

_TITLE_PERIOD_RE = re.compile(
    r"(20\d{2})\s*年?\s*(年度|年报|半年度|半年报|第一季度|一季报|第三季度|三季报)"
)


def fetch_fundamental_rows(code6: str) -> list[dict[str, Any]]:
    """通过 akshare 获取原始财务数据行。

    Args:
        code6: 6位股票代码（不带前缀）

    Returns:
        原始财务数据行列表，失败返回空列表
    """
    try:
        df = ak.stock_financial_analysis_indicator(symbol=code6)
        if df is None or df.empty:
            return []

        from quant.data.research.base import records_from_payload

        result = records_from_payload(df)
        return list(result) if isinstance(result, list) else []
    except Exception as e:
        logger.warning("akshare fund fetch failed for %s: %s", code6, e)
        return []


def fetch_fundamental_rows_with_cache(code6: str) -> list[dict[str, Any]]:
    """带缓存的财务数据获取（用于非实时场景）。"""
    from quant.valuation.data_loader import fetch_fundamental_rows

    return fetch_fundamental_rows(code6)


def _period_from_title(title: str) -> str | None:
    m = _TITLE_PERIOD_RE.search(title or "")
    if not m:
        return None
    year, kind = m.group(1), m.group(2)
    if kind in ("年度", "年报"):
        return f"{year}-12-31"
    if kind in ("半年度", "半年报"):
        return f"{year}-06-30"
    if kind in ("第一季度", "一季报"):
        return f"{year}-03-31"
    if kind in ("第三季度", "三季报"):
        return f"{year}-09-30"
    return None


def _pick_col(row: dict[str, Any], *names: str) -> str:
    for n in names:
        if n in row and row[n] not in (None, ""):
            return str(row[n])
    # 宽松：列名包含关键词
    for k, v in row.items():
        if v in (None, ""):
            continue
        ks = str(k)
        if any(n in ks for n in names):
            return str(v)
    return ""


def fetch_publish_date_map_cninfo(
    code6: str,
    *,
    start_date: str = "20180101",
    end_date: str | None = None,
) -> dict[str, str]:
    """巨潮按股公告 → {report_period: publish_date}；失败返回空 dict。

    全市场 yjbb 过慢，不在热路径使用；本接口按代码拉取，适合 enrichment。
    """
    from datetime import date

    end = (end_date or date.today().strftime("%Y%m%d")).replace("-", "")[:8]
    start = str(start_date).replace("-", "")[:8]
    out: dict[str, str] = {}
    try:
        df = ak.stock_zh_a_disclosure_report_cninfo(
            symbol=code6,
            start_date=start,
            end_date=end,
        )
    except Exception as e:
        logger.info("cninfo disclosure fetch failed for %s: %s", code6, e)
        return out
    if df is None or getattr(df, "empty", True):
        return out
    try:
        from quant.data.research.base import records_from_payload

        rows = list(records_from_payload(df) or [])
    except Exception:
        rows = df.to_dict("records") if hasattr(df, "to_dict") else []
    for row in rows:
        title = _pick_col(row, "公告标题", "标题", "title")
        pub = _pick_col(row, "公告时间", "公告日期", "发布时间", "noticeDate")[:10]
        period = _period_from_title(title)
        if not period or not pub or len(pub) < 8:
            continue
        # 同一报告期取最早公告日（更贴近首次披露）
        prev = out.get(period)
        if prev is None or pub < prev:
            out[period] = pub
    return out


def fetch_publish_date_map_yjbb_period(report_period: str) -> dict[str, str]:
    """东方财富业绩报表：单报告期全市场 {code6: 最新公告日期}（慢，仅批处理/预热）。"""
    period = str(report_period).replace("-", "")[:8]
    out: dict[str, str] = {}
    try:
        df = ak.stock_yjbb_em(date=period)
    except Exception as e:
        logger.warning("yjbb_em fetch failed for %s: %s", period, e)
        return out
    if df is None or getattr(df, "empty", True):
        return out
    try:
        from quant.data.research.base import records_from_payload

        rows = list(records_from_payload(df) or [])
    except Exception:
        rows = df.to_dict("records") if hasattr(df, "to_dict") else []
    for row in rows:
        code = _pick_col(row, "股票代码", "code", "证券代码").zfill(6)[-6:]
        pub = _pick_col(row, "最新公告日期", "公告日期", "publish_date")[:10]
        if code.isdigit() and len(code) == 6 and len(pub) >= 8:
            out[code] = pub
    return out
