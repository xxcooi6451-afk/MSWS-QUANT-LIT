"""单一允许的回测/研究 data_source 名单（P2-1）。

``FeedConfig`` 的多源 fallback 列表是另一套（网络 provider 链），
与回测入口允许的 ``data_source`` 配置项区分开；本模块只管后者。
"""
from __future__ import annotations

from typing import Final

ALLOWED_DATA_SOURCES: Final[frozenset[str]] = frozenset({
    "tencent",
    "feed",
    "tdx",
    "tdx_local",
    "stockdb",
    "stockdb_local",
})

# 证据正文只允许来自明确审核的官方站点。接口同时接受真实子域名，
# 不会把 evilcninfo.com.cn 或 cninfo.com.cn.evil.test 误判为合法来源。
ALLOWED_EVIDENCE_DOMAINS: Final[frozenset[str]] = frozenset({
    "cninfo.com.cn",
    "sse.com.cn",
    "szse.cn",
    "stats.gov.cn",
    "pbc.gov.cn",
    "customs.gov.cn",
    "www.gov.cn",
})

__all__ = ["ALLOWED_DATA_SOURCES", "ALLOWED_EVIDENCE_DOMAINS"]
