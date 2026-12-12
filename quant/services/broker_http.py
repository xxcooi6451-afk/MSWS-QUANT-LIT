"""券商接入共用的 HTTP 会话创建。

网络访问集中在 service 层（G7 契约：quant 包内网络符号只允许落在
``services/`` 与 ``quant/data/``），券商实现不再直接 import requests。
"""
from __future__ import annotations

from collections.abc import Mapping

import requests

DEFAULT_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "User-Agent": "VibeTrading/1.0",
}


def new_session(headers: Mapping[str, str] | None = None) -> requests.Session:
    """创建带默认请求头的会话（券商接入专用）。"""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    if headers:
        session.headers.update(dict(headers))
    return session
