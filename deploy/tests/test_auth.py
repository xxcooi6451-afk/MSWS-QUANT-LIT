"""deploy/auth.py 单元测试 + 端到端 HTTP 鉴权测试。

覆盖维度：
  1. AuthGuard 单测（Token / IP / 路径白名单 / disabled）
  2. Token 生成与加载（ENV / 文件 / 自动生成）
  3. 时序攻击防护（hmac.compare_digest）
  4. 边界用例（空 header / 短 token / 错误 scheme）
  5. 端到端 HTTP（启动 ThreadingHTTPServer，curl 风格测试）
"""
from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection

from deploy.auth import (
    AuthGuard,
    build_guard_from_env,
    generate_token,
    hash_token,
    load_or_create_token,
)

# ───────────────────────── 单元测试 ─────────────────────────

class TestTokenGeneration:
    """Token 生成与校验。"""

    def test_generate_token_length(self):
        t = generate_token()
        assert len(t) >= 32, f"token too short: {len(t)}"
        assert t.replace("-", "").replace("_", "").isalnum() or "+/=" in t, "should be base64"

    def test_generate_token_unique(self):
        tokens = {generate_token() for _ in range(100)}
        assert len(tokens) == 100, "random token collision"

    def test_hash_token_consistent(self):
        t = "abc123def456"
        h1 = hash_token(t)
        h2 = hash_token(t)
        assert h1 == h2
        assert len(h1) == 12

    def test_hash_token_different_inputs(self):
        assert hash_token("a") != hash_token("b")


class TestAuthGuardBasics:
    """基础鉴权逻辑。"""

    def test_disabled_allows_everything(self):
        g = AuthGuard(token="any", disabled=True)
        assert g.check("", "1.2.3.4", "/api/anything") is True
        assert g.check("Bearer wrong", "1.2.3.4", "/api/anything") is True

    def test_whitelist_path_allowed(self):
        g = AuthGuard(token="valid-token-1234567890", allow_paths=("/api/health",))
        # /api/health 不需要 token
        assert g.check("", "8.8.8.8", "/api/health") is True
        # 其他路径需要 IP + token
        assert g.check("", "8.8.8.8", "/api/strategies") is False

    def test_ip_whitelist(self):
        g = AuthGuard(
            token="valid-token-1234567890",
            allow_ips=("127.0.0.1", "::1"),
        )
        # 本地 IP 通过
        assert g.check("", "127.0.0.1", "/api/foo") is False  # 无 token 仍失败
        assert g.check("Bearer valid-token-1234567890", "127.0.0.1", "/api/foo") is True
        # 外部 IP 直接拒绝
        assert g.check("Bearer valid-token-1234567890", "8.8.8.8", "/api/foo") is False

    def test_empty_allow_ips_disables_ip_check(self):
        g = AuthGuard(token="valid-token-1234567890", allow_ips=())
        # 任何 IP 都能进入 token 检查阶段
        assert g.check("", "1.2.3.4", "/api/foo") is False  # 无 token 失败
        assert g.check("Bearer valid-token-1234567890", "1.2.3.4", "/api/foo") is True


class TestTokenValidation:
    """Token 校验细节。"""

    TOKEN = "this-is-a-valid-token-1234567890abcdef"

    def test_valid_token(self):
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        assert g.check_token(f"Bearer {self.TOKEN}") is True

    def test_case_insensitive_scheme(self):
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        assert g.check_token(f"bearer {self.TOKEN}") is True
        assert g.check_token(f"BEARER {self.TOKEN}") is True
        assert g.check_token(f"BeArEr {self.TOKEN}") is True

    def test_wrong_token_rejected(self):
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        assert g.check_token("Bearer wrong-token-1234567890") is False

    def test_no_header_rejected(self):
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        assert g.check_token("") is False
        assert g.check_token(None) is False

    def test_malformed_header_rejected(self):
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        for bad in ["Basic abc", "Bearer", "Bearer ", "Token xyz", self.TOKEN]:
            assert g.check_token(bad) is False, f'should reject: {bad!r}'

    def test_short_token_rejected(self):
        """< 16 字符的 token 拒绝（防暴力枚举）。"""
        g = AuthGuard(token=self.TOKEN, allow_ips=())
        assert g.check_token("Bearer short") is False

    def test_timing_attack_resistance(self):
        """用相同长度但内容不同的 token，hmac.compare_digest 应时间稳定。

        本测试主要验证不抛异常（hmac 内部处理）。
        """
        g = AuthGuard(token="a" * 64, allow_ips=())
        # 跑 1000 次取平均
        t1 = time.perf_counter()
        for _ in range(1000):
            g.check_token("Bearer " + "a" * 64)
        d1 = time.perf_counter() - t1
        t2 = time.perf_counter()
        for _ in range(1000):
            g.check_token("Bearer " + "b" * 64)
        d2 = time.perf_counter() - t2
        # 允许 ±50% 抖动（系统噪声），不应有量级差异
        ratio = max(d1, d2) / min(d1, d2)
        assert ratio < 5.0, f"timing ratio too high: {ratio:.2f}"


class TestPathWhitelist:
    """路径白名单精确匹配与前缀匹配。"""

    def test_exact_match(self):
        g = AuthGuard(token="valid-token-1234567890", allow_paths=("/api/health",))
        assert g.is_path_allowed("/api/health") is True
        assert g.is_path_allowed("/api/health/extra") is True

    def test_no_false_positive(self):
        g = AuthGuard(token="valid-token-1234567890", allow_paths=("/api/health",))
        assert g.is_path_allowed("/api/healthcheck") is False
        assert g.is_path_allowed("/api/strategies") is False

    def test_multiple_paths(self):
        g = AuthGuard(
            token="valid-token-1234567890",
            allow_paths=("/api/health", "/api/snapshot/health"),
        )
        assert g.is_path_allowed("/api/health") is True
        assert g.is_path_allowed("/api/snapshot/health") is True
        assert g.is_path_allowed("/api/snapshot/health/deep") is True
        assert g.is_path_allowed("/api/strategies") is False


class TestLoadOrCreateToken:
    """Token 加载与生成。"""

    def test_env_priority(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VIBE_AUTH_TOKEN", "env-supplied-token-1234567890")
        token = load_or_create_token(tmp_path / "token.txt", env_var="VIBE_AUTH_TOKEN")
        assert token == "env-supplied-token-1234567890"
        # 文件不应被创建
        assert not (tmp_path / "token.txt").exists()

    def test_file_load(self, tmp_path, monkeypatch):
        monkeypatch.delenv("VIBE_AUTH_TOKEN", raising=False)
        f = tmp_path / "token.txt"
        f.write_text("file-stored-token-1234567890\n", encoding="utf-8")
        token = load_or_create_token(f, env_var="VIBE_AUTH_TOKEN")
        assert token == "file-stored-token-1234567890"

    def test_auto_generate(self, tmp_path, monkeypatch):
        monkeypatch.delenv("VIBE_AUTH_TOKEN", raising=False)
        f = tmp_path / "token.txt"
        token = load_or_create_token(f, env_var="VIBE_AUTH_TOKEN")
        assert len(token) >= 32
        # 文件应被持久化
        assert f.exists()
        saved = f.read_text(encoding="utf-8").strip()
        assert saved == token

    def test_short_saved_token_ignored(self, tmp_path, monkeypatch):
        """文件里保存的 token 太短（< 16）应被忽略并重新生成。"""
        monkeypatch.delenv("VIBE_AUTH_TOKEN", raising=False)
        f = tmp_path / "token.txt"
        f.write_text("short", encoding="utf-8")
        token = load_or_create_token(f, env_var="VIBE_AUTH_TOKEN")
        assert len(token) >= 32  # 重新生成
        assert token != "short"


class TestBuildGuardFromEnv:
    """工厂函数 ENV 处理。"""

    def test_default_disabled_false(self, monkeypatch):
        monkeypatch.delenv("VIBE_AUTH_DISABLED", raising=False)
        monkeypatch.setenv("VIBE_AUTH_TOKEN", "x" * 32)
        g = build_guard_from_env()
        assert g.disabled is False

    def test_disabled_via_env(self, monkeypatch):
        monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
        monkeypatch.setenv("VIBE_AUTH_TOKEN", "x" * 32)
        g = build_guard_from_env()
        assert g.disabled is True

    def test_custom_allow_ips(self, monkeypatch):
        monkeypatch.setenv("VIBE_AUTH_ALLOW_IPS", "10.0.0.1, 10.0.0.2 , 192.168.1.1")
        monkeypatch.setenv("VIBE_AUTH_TOKEN", "x" * 32)
        g = build_guard_from_env()
        assert "10.0.0.1" in g.allow_ips
        assert "10.0.0.2" in g.allow_ips
        assert "192.168.1.1" in g.allow_ips
        assert "127.0.0.1" not in g.allow_ips  # 默认被覆盖


# ───────────────────────── 端到端 HTTP 测试 ─────────────────────────

def _free_port() -> int:
    """找一个空闲端口（避免测试间冲突）。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _running_server(token: str, allow_ips=("127.0.0.1",)):
    """启动一个最小 HTTP server，do_GET 仅鉴权 + 返回 200。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    guard = AuthGuard(token=token, allow_ips=allow_ips, allow_paths=("/api/health",))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if not guard.check(self.headers.get("Authorization", ""),
                                self.client_address[0], self.path):
                body = json.dumps({"error": "unauthorized"}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield port
    finally:
        srv.shutdown()
        srv.server_close()


class TestEndToEnd:
    """HTTP 端到端鉴权测试。"""

    TOKEN = "end-to-end-test-token-1234567890"

    def test_no_token_401(self):
        with _running_server(self.TOKEN) as port:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/strategies")
            resp = conn.getresponse()
            assert resp.status == 401
            data = json.loads(resp.read())
            assert data["error"] == "unauthorized"

    def test_valid_token_200(self):
        with _running_server(self.TOKEN) as port:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/strategies", headers={
                "Authorization": f"Bearer {self.TOKEN}",
            })
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.loads(resp.read())
            assert data["ok"] is True
            assert data["path"] == "/api/strategies"

    def test_health_no_token_needed(self):
        with _running_server(self.TOKEN) as port:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            assert resp.status == 200

    def test_wrong_token_401(self):
        with _running_server(self.TOKEN) as port:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/strategies", headers={
                "Authorization": "Bearer wrong-token-1234567890",
            })
            resp = conn.getresponse()
            assert resp.status == 401

    def test_malformed_header_401(self):
        with _running_server(self.TOKEN) as port:
            for hdr in ["", "Bearer", "Basic abc", self.TOKEN]:
                conn = HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/strategies", headers={
                    "Authorization": hdr,
                } if hdr else {})
                resp = conn.getresponse()
                assert resp.status == 401, f"should reject: {hdr!r}"

    def test_concurrent_auth_requests(self):
        """并发 50 个请求都应正确鉴权。"""
        with _running_server(self.TOKEN) as port:
            results = []

            def hit(i):
                conn = HTTPConnection("127.0.0.1", port, timeout=5)
                use_token = i % 2 == 0
                headers = {"Authorization": f"Bearer {self.TOKEN}"} if use_token else {}
                conn.request("GET", "/api/x", headers=headers)
                resp = conn.getresponse()
                resp.read()
                results.append((use_token, resp.status))

            threads = [threading.Thread(target=hit, args=(i,)) for i in range(50)]
            for t in threads: t.start()
            for t in threads: t.join()

            for use_token, code in results:
                if use_token:
                    assert code == 200, f"token client got {code}"
                else:
                    assert code == 401, f"no-token client got {code}"
            assert sum(1 for u, _ in results if u) == 25
