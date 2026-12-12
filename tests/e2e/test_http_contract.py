"""E-2 HTTP 契约层（纯 stdlib，不依赖浏览器）。

覆盖范围：
  E-2.5  SPA 入口返回 HTML
  E-2.6  CSRF cookie 下发（Double-Submit 模式）
  E-2.7  /common.css 静态资源
  E-2.8  /js/core.js + /js/utils.js 静态资源
  E-2.9  /api/audit/summary 结构
  E-2.10 /api/audit/events 结构

设计动机：
  - 这 6 个用例只验 HTTP 行为（status / content-type / body shape），
    不需要真实浏览器引擎。
  - 用 stdlib（urllib + json）保证 CI fast 阶段无额外依赖。
  - 若 app 未监听，自动跳过（与 Playwright 套件一致）。

运行：
  VIBE_E2E_BASE_URL=http://127.0.0.1:8765 \
    python -m pytest tests/e2e/test_http_contract.py -v
"""
from __future__ import annotations

import json
import os
import socket
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

BASE_URL = os.environ.get("VIBE_E2E_BASE_URL", "http://127.0.0.1:8765")
TIMEOUT_S = float(os.environ.get("VIBE_E2E_TIMEOUT_S", "5"))


# ── helpers ──────────────────────────────────────────────────────────


def _reachable(url: str, timeout: float = 1.0) -> bool:
    """TCP 探测（不发请求）；与 Playwright 套件保持一致的 skip 语义。"""
    p = urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _http_get(path: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
    """GET → (status, response_headers, raw_body)。捕获 HTTPError。"""
    url = BASE_URL + path
    req = Request(url, headers=headers or {})
    try:
        with urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


import pytest


@pytest.fixture(scope="module", autouse=True)
def _skip_if_app_down():
    """模块级 fixture：app 不可达则整文件 skip。"""
    if not _reachable(BASE_URL):
        pytest.skip(f"vibe-trading app not reachable at {BASE_URL}")


def _json_or_none(body: bytes) -> object | None:
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


# ─────────────── 用例 ───────────────


def test_spa_entrypoint_returns_html():
    """E-2.5: SPA 入口 GET / 返回 200 + HTML。

    hash-router 模式：所有 SPA 路由都返回同一个 app.html。
    """
    status, headers, _ = _http_get("/")
    assert status == 200, f"GET / failed: {status}"
    ctype = headers.get("Content-Type", headers.get("content-type", ""))
    assert "text/html" in ctype.lower(), f"unexpected content-type: {ctype!r}"


def test_csrf_cookie_set_on_html():
    """E-2.6: 访问 HTML 时服务端下发 csrftoken cookie。

    S-3 Double-Submit：cookie 不设 HttpOnly（JS 须能读），
    但验证用 HMAC（即使 XSS 偷走也无法伪造）。
    """
    status, headers, _ = _http_get("/")
    assert status == 200
    # urllib 把多次 Set-Cookie 折叠为 "set-cookie: a=1, b=2"（逗号分隔）
    raw = headers.get("Set-Cookie", headers.get("set-cookie", ""))
    # 退化：可能多个 Set-Cookie 折叠
    assert raw, f"no Set-Cookie header: {headers!r}"
    # csrftoken 出现即可（其余属性可能在另一条 header）
    assert "csrftoken=" in raw, f"missing csrftoken: {raw!r}"


def test_static_css_loads():
    """E-2.7: /common.css 200 + text/css。"""
    status, headers, _ = _http_get("/common.css")
    assert status == 200, f"common.css failed: {status}"
    ctype = headers.get("Content-Type", headers.get("content-type", ""))
    assert "text/css" in ctype.lower(), f"unexpected content-type: {ctype!r}"


def test_static_js_loads():
    """E-2.8: /js/core.js + /js/utils.js 200 + JavaScript。"""
    for path in ("/js/core.js", "/js/utils.js"):
        status, headers, _ = _http_get(path)
        assert status == 200, f"{path} failed: {status}"
        ctype = headers.get("Content-Type", headers.get("content-type", ""))
        assert "javascript" in ctype.lower() or "ecmascript" in ctype.lower(), \
            f"{path} unexpected content-type: {ctype!r}"


def test_audit_summary_shape():
    """E-2.9: /api/audit/summary 返回 {days:int, by_event:dict}。

    A-1 契约：days 默认 2，by_event 是 event → count 映射。
    """
    status, _, body = _http_get("/api/audit/summary?days=2")
    if status == 401:
        pytest.skip("auth enabled and no token; skip audit assertion")
    assert status == 200, f"audit/summary failed: {status}"
    data = _json_or_none(body)
    assert isinstance(data, dict), f"non-json body: {body[:200]!r}"
    assert isinstance(data.get("days"), int), f"days field: {data}"
    assert isinstance(data.get("by_event"), dict), f"by_event field: {data}"
    # by_event 值必须都是 int（计数）
    for ev, cnt in data["by_event"].items():
        assert isinstance(cnt, int), f"by_event[{ev!r}] not int: {cnt!r}"


def test_audit_events_shape():
    """E-2.10: /api/audit/events 返回 {days, items:list}。

    items 每条至少含 event + ts 字段。
    """
    status, _, body = _http_get("/api/audit/events?days=2&limit=10")
    if status == 401:
        pytest.skip("auth enabled and no token; skip audit assertion")
    assert status == 200, f"audit/events failed: {status}"
    data = _json_or_none(body)
    assert isinstance(data, dict), f"non-json body: {body[:200]!r}"
    assert isinstance(data.get("days"), int)
    assert isinstance(data.get("items"), list)
    # 每条至少含 ts + method + path（access log 通用字段）
    for ev in data["items"][:5]:
        assert "ts" in ev, f"missing ts field: {ev}"
        # request-style 必须有 method/path；event-style 必须有 event
        is_request = "method" in ev or "path" in ev
        is_event = "event" in ev
        assert is_request or is_event, \
            f"neither request-style (method/path) nor event-style (event): {ev}"


def test_health_endpoint():
    """E-2.11: /api/health 200 + ok=true + ts:int（HTTP 契约版，无浏览器依赖）。"""
    status, _, body = _http_get("/api/health")
    assert status == 200
    data = _json_or_none(body)
    assert isinstance(data, dict)
    assert data.get("ok") is True
    assert isinstance(data.get("ts"), int)


def test_auth_status_shape():
    """E-2.12: /api/auth/status 返回 JSON 结构（HTTP 契约版）。

    不论 auth enabled / disabled，至少有一个可识别字段。
    """
    status, _, body = _http_get("/api/auth/status")
    # auth enabled + 非白名单 → 401；auth disabled → 200；本地白名单 → 200
    if status == 401:
        pytest.skip("auth enabled and IP not whitelisted")
    assert status == 200
    data = _json_or_none(body)
    assert isinstance(data, dict)
    # 必有 auth_required 字段（不论值）
    assert "auth_required" in data, f"unexpected auth/status shape: {data}"
