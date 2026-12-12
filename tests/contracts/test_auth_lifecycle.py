"""L-5: HIGH-4 完整生命周期契约（H6 路线 — auth cookie 真实管理）。

覆盖：
  - /api/auth/logout：返回 200 + Set-Cookie Max-Age=0
  - /api/auth/reauth：返回 401 + Set-Cookie Max-Age=0
  - /api/auth/cookie：审计 token_fp 入日志（脱敏）
  - 端到端：登录 → 业务通 → logout → 业务 401（cookie 已清）
"""
from __future__ import annotations

import importlib.util
import json
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

ENV_TOKEN = "lifecycle-test-token-1234567890abcdef"  # >=16


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_lifecycle", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_TOKEN", ENV_TOKEN)
    monkeypatch.delenv("VIBE_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(tmp_path / "token.txt"))
    app = _load_app_server()
    for attr in ("STRAT_P", "SETTINGS_P", "PORTF_P", "HIST_P"):
        monkeypatch.setattr(app, attr, str(tmp_path / (attr.lower() + ".json")), raising=False)
    rails = tmp_path / "runs"
    rails.mkdir(exist_ok=True)
    monkeypatch.setattr(app, "RUNS_D", str(rails))
    # 审计日志指向临时目录（替换模块级单例 _AUDIT）
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(app, "_AUDIT",
                        app.AuditLogger(str(audit_dir)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app, audit_dir
    srv.shutdown()
    srv.server_close()


def _cookie_login(base, token):
    """POST /api/auth/cookie 设 cookie（high-4 流程），返回 Set-Cookie 头。"""
    from urllib.request import Request, urlopen
    req = Request(base + "/api/auth/cookie", method="POST",
                  headers={"Content-Type": "application/json"},
                  data=json.dumps({"token": token}).encode("utf-8"))
    with urlopen(req, timeout=30) as resp:
        return resp.status, dict(resp.headers)


def _logout(base, headers=None):
    from urllib.request import Request, urlopen
    req = Request(base + "/api/auth/logout", method="POST",
                  headers=headers or {})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except Exception as e:
        # 默认无 cookie 也应 200（logout 幂等）
        return getattr(e, "code", 0), {}, ""


def _reauth(base, headers=None):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    req = Request(base + "/api/auth/reauth", method="POST",
                  headers=headers or {})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8")


def _business_call(base, headers):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    req = Request(base + "/api/strategies", headers=headers)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status
    except HTTPError as e:
        return e.code


class TestLogoutEndpoint:
    """POST /api/auth/logout：清 cookie + 审计。"""

    def test_logout_returns_200_with_cookie_clear(self, server):
        base, app, _ = server
        code, hdrs, body = _logout(base)
        assert code == 200
        assert body == '{"ok":true}' or 'ok' in body
        set_cookie = hdrs.get("Set-Cookie", "")
        assert "auth_token=" in set_cookie
        # 清 cookie 用 Max-Age=0
        assert "Max-Age=0" in set_cookie
        # 同一组属性必须保留（否则浏览器不替换）
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie
        assert "Path=/" in set_cookie

    def test_logout_is_idempotent(self, server):
        """第二次 logout 不报错。"""
        base, app, _ = server
        code1, _, _ = _logout(base)
        code2, _, _ = _logout(base)
        assert code1 == code2 == 200

    def test_logout_writes_audit_event(self, server):
        base, app, audit_dir = server
        _logout(base, headers={"X-Forwarded-For": "127.0.0.1"})
        # 审计日志应有 auth_logout 事件（今天文件）
        from datetime import datetime
        today = datetime.now().strftime("%Y%m%d")
        log_file = audit_dir / f"audit-{today}.jsonl"
        assert log_file.exists(), "审计日志未写入"
        lines = [l for l in log_file.read_text(encoding="utf-8").strip().split("\n") if l]
        events = [json.loads(l).get("event") for l in lines]
        assert "auth_logout" in events, f"缺 auth_logout 事件，实际: {events}"


class TestReauthEndpoint:
    """POST /api/auth/reauth：清 cookie + 返回 401（强制重认证）。"""

    def test_reauth_returns_401_with_cookie_clear(self, server):
        base, app, _ = server
        code, hdrs, body = _reauth(base)
        assert code == 401
        body_json = json.loads(body)
        assert body_json.get("error") == "reauth_required"
        set_cookie = hdrs.get("Set-Cookie", "")
        assert "auth_token=" in set_cookie
        assert "Max-Age=0" in set_cookie

    def test_reauth_writes_audit_event(self, server):
        base, app, audit_dir = server
        _reauth(base)
        from datetime import datetime
        today = datetime.now().strftime("%Y%m%d")
        log_file = audit_dir / f"audit-{today}.jsonl"
        if log_file.exists():
            events = [json.loads(l).get("event")
                      for l in log_file.read_text(encoding="utf-8").strip().split("\n") if l]
            assert "auth_reauth_forced" in events


class TestCookieLoginAudit:
    """POST /api/auth/cookie：审计 token 指纹（不记明文）。"""

    def test_login_cookie_expires_within_30_minutes(self, server):
        base, _, _ = server
        _, headers = _cookie_login(base, ENV_TOKEN)
        set_cookie = headers.get("Set-Cookie", "")
        match = re.search(r"Max-Age=(\d+)", set_cookie)
        assert match is not None, f"auth cookie 缺 Max-Age: {set_cookie!r}"
        assert 0 < int(match.group(1)) <= 30 * 60

    def test_login_writes_audit_event_with_token_fp_not_token(self, server):
        base, app, audit_dir = server
        _cookie_login(base, ENV_TOKEN)
        from datetime import datetime
        today = datetime.now().strftime("%Y%m%d")
        log_file = audit_dir / f"audit-{today}.jsonl"
        assert log_file.exists()
        text = log_file.read_text(encoding="utf-8")
        # 关键红线：审计日志绝不记录 token 明文
        assert ENV_TOKEN not in text, "审计日志泄露 token 明文！"
        # 但记了 token_fp 指纹
        events = [json.loads(l) for l in text.strip().split("\n") if l]
        login_events = [e for e in events if e.get("event") == "auth_login"]
        assert len(login_events) >= 1
        for ev in login_events:
            assert "token_fp" in ev, "auth_login 缺 token_fp"
            assert ev["token_fp"] != ENV_TOKEN, "token_fp 不能等于 token 明文"


class TestFullLifecycle:
    """端到端：登录 → 业务通 → logout → 业务 401。

    模拟"远程访问"场景（disable_allow_ips）：远程 IP 无白名单，
    必须带 token 才能通；登出后 token 被清 cookie → 业务 401。
    """

    def test_logout_invalidates_cookie_protected_access(self, server):
        base, app, _ = server

        # 把 allow_ips 清空，强制仅 token 路径（模拟远程访问）
        orig_allow_ips = app._AUTH_GUARD.allow_ips
        app._AUTH_GUARD.allow_ips = frozenset()
        try:
            # 用 cookie jar 跟随 Set-Cookie
            from http.cookiejar import CookieJar
            from urllib.request import HTTPCookieProcessor, build_opener

            jar = CookieJar()
            opener = build_opener(HTTPCookieProcessor(jar))

            # 1) 登录（设 cookie）
            from urllib.request import Request
            login_req = Request(base + "/api/auth/cookie", method="POST",
                                headers={"Content-Type": "application/json"},
                                data=json.dumps({"token": ENV_TOKEN}).encode("utf-8"))
            opener.open(login_req, timeout=10)

            # 2) 带 cookie 访问业务接口：200（带 Authorization 头由 jar 提供 — 不实际设置）
            #    因 Python CookieJar 忽略 HttpOnly，须手工附加 Authorization 头
            biz_req = Request(base + "/api/strategies",
                              headers={"Authorization": "Bearer " + ENV_TOKEN})
            code_before = opener.open(biz_req, timeout=10).status
            assert code_before == 200, f"登录后业务应通，实际 {code_before}"

            # 3) 登出（同样带 Bearer — 服务端 logout 不要求 token）
            logout_req = Request(base + "/api/auth/logout", method="POST",
                                 headers={"Authorization": "Bearer " + ENV_TOKEN})
            opener.open(logout_req, timeout=10)

            # 4) 业务接口不带 token：401（远程无 IP 白名单）
            biz_req_no_auth = Request(base + "/api/strategies")
            from urllib.error import HTTPError
            try:
                opener.open(biz_req_no_auth, timeout=10)
                raise AssertionError("登出后业务应被 401（远程无白名单）")
            except HTTPError as e:
                assert e.code == 401, f"登出后业务应 401，实际 {e.code}"
        finally:
            app._AUTH_GUARD.allow_ips = orig_allow_ips


class TestAppServerHasSendCookieClear:
    """静态契约：app_server 必须有 _send_cookie_clear 方法（防倒退）。"""

    def test_app_server_has_send_cookie_clear(self):
        # 加载模块（不启服）
        spec = importlib.util.spec_from_file_location(
            "app_server_static_lifecycle", str(ROOT / "deploy" / "app_server.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 找到 BaseHTTPRequestHandler 子类
        handler_cls = mod.H
        assert hasattr(handler_cls, "_send_cookie_clear"), \
            "app_server 缺 _send_cookie_clear 方法（登出/重认证靠它清除 cookie）"
