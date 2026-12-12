"""W3.1 鉴权契约测试：AuthGuard 判定 + token 工厂 + /api/auth/status 与门控端到端。

三层覆盖：
1. 纯单元：AuthGuard.check 判定（disabled/路径白名单/IP 白名单/token 校验与优先级）
2. 纯单元：build_guard_from_env / load_or_create_token（ENV 优先/文件读取/生成持久化/禁用）
3. 起服端到端：/api/auth/status 三分支 + 受保护接口的 401/200 门控

红线：本任务只补契约测试，不改并行会话的在途实现。
"""
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

from deploy.auth import AuthGuard, generate_token, load_or_create_token  # noqa: E402

# ══════════════════════════════════════════════════════════════════
# 1) AuthGuard 判定（纯单元，零网络）
# ══════════════════════════════════════════════════════════════════

TOKEN = "test-token-0123456789-abcdef"  # len>=16


def _g(**kw):
    kw.setdefault("token", TOKEN)
    return AuthGuard(**kw)


def test_check_token_valid():
    g = _g()
    assert g.check_token("Bearer " + TOKEN) is True


def test_check_token_rejects_wrong():
    g = _g()
    assert g.check_token("Bearer wrong-token-1234567890") is False


def test_check_token_rejects_no_header():
    g = _g()
    assert g.check_token("") is False


def test_check_token_rejects_non_bearer_scheme():
    g = _g()
    assert g.check_token("Basic " + TOKEN) is False


def test_check_token_rejects_short_token():
    g = _g()
    assert g.check_token("Bearer short") is False


def test_path_allowlist_bypasses_token():
    g = _g(allow_paths=("/api/health", "/api/auth/status"))
    # 路径白名单：即使无 token 也放行
    assert g.check("", "127.0.0.1", "/api/health") is True
    assert g.check("", "127.0.0.1", "/api/auth/status") is True
    # 白名单前缀（下划线路径）也放行
    assert g.check("", "127.0.0.1", "/api/auth/status/extra") is True


def test_ip_not_allowlisted_rejects_even_with_token():
    g = _g(allow_ips=("10.0.0.1",))
    assert g.check("Bearer " + TOKEN, "8.8.8.8", "/api/strategies") is False


def test_disabled_allows_everything():
    g = _g(disabled=True)
    assert g.check("", "8.8.8.8", "/api/strategies") is True
    assert g.check("Bearer bad", "8.8.8.8", "/api/anything") is True


def test_check_priority_disabled_over_all():
    # disabled 最高优先：即便非白名单 IP / 无效 token 也放行
    g = _g(disabled=True, allow_ips=("10.0.0.1",))
    assert g.check("", "8.8.8.8", "/api/anything") is True


def test_empty_allow_ips_means_unrestricted_by_ip():
    g = _g(allow_ips=())
    # IP 不限，但 token 仍需校验
    assert g.check("Bearer " + TOKEN, "8.8.8.8", "/api/anything") is True
    assert g.check("", "8.8.8.8", "/api/anything") is False


# ══════════════════════════════════════════════════════════════════
# 2) token 工厂（load_or_create_token / build_guard_from_env）
# ══════════════════════════════════════════════════════════════════

def test_load_or_create_token_env_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_TOKEN", "env-token-abcdefghijklmnop")
    fp = tmp_path / "token.txt"
    fp.write_text("file-token-abcdefghijklmnop\n", encoding="utf-8")
    assert load_or_create_token(fp) == "env-token-abcdefghijklmnop"


def test_load_or_create_token_reads_file(tmp_path, monkeypatch):
    monkeypatch.delenv("VIBE_AUTH_TOKEN", raising=False)
    fp = tmp_path / "token.txt"
    fp.write_text("persisted-token-abcdefghij\n", encoding="utf-8")
    assert load_or_create_token(fp) == "persisted-token-abcdefghij"


def test_load_or_create_token_generates_and_persists(tmp_path, monkeypatch):
    monkeypatch.delenv("VIBE_AUTH_TOKEN", raising=False)
    fp = tmp_path / "sub" / "token.txt"
    tok = load_or_create_token(fp)
    assert len(tok) >= 16
    assert fp.exists()
    assert fp.read_text(encoding="utf-8").strip() == tok


def test_build_guard_from_env_disabled_flag(monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
    monkeypatch.setenv("VIBE_AUTH_TOKEN", "x" * 32)
    g = build_guard_from_env_for_test(monkeypatch, "deploy/data/auth_token.txt")
    assert g.disabled is True


def test_build_guard_from_env_ip_allowlist(monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_ALLOW_IPS", "10.0.0.1, 10.0.0.2")
    monkeypatch.setenv("VIBE_AUTH_TOKEN", "x" * 32)
    g = build_guard_from_env_for_test(monkeypatch, "deploy/data/auth_token.txt")
    assert g.allow_ips == frozenset(("10.0.0.1", "10.0.0.2"))


def build_guard_from_env_for_test(monkeypatch, token_file):
    """在受控 ENV 下重建 build_guard_from_env（避免污染真实 token 文件）。"""
    from deploy import auth as auth_mod

    p = Path(token_file)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x" * 32 + "\n", encoding="utf-8")
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(p.absolute()))
    return auth_mod.build_guard_from_env(p)


def test_generate_token_length_and_urlsafe():
    t = generate_token(32)
    assert len(t) >= 32
    # URL-safe 字符集
    assert set(t) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


# ══════════════════════════════════════════════════════════════════
# 3) 端到端：/api/auth/status 三分支 + 受保护接口门控
# ══════════════════════════════════════════════════════════════════

ENV_TOKEN = "e2e-token-0123456789abcdef"


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_auth_guard", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def server(tmp_path, monkeypatch):
    """加载 app_server（测试专用：token 由 ENV 注入，路径指向 tmp），返回 (base, app)。"""
    monkeypatch.setenv("VIBE_AUTH_TOKEN", ENV_TOKEN)
    monkeypatch.delenv("VIBE_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(tmp_path / "token.txt"))
    app = _load_app_server()
    for attr in ("STRAT_P", "SETTINGS_P", "PORTF_P", "HIST_P"):
        monkeypatch.setattr(app, attr, str(tmp_path / (attr.lower() + ".json")), raising=False)
    rails = tmp_path / "runs"
    rails.mkdir(exist_ok=True)
    monkeypatch.setattr(app, "RUNS_D", str(rails))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app
    srv.shutdown()
    srv.server_close()


def _req(base, path, token=None):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    headers = {}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = Request(base + path, headers=headers)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_auth_status_enabled_returns_token_env(server):
    # M-Q4: token 不再明文回显，改为布尔标记
    base, app = server
    code, body = _req(base, "/api/auth/status")
    assert code == 200
    assert body["auth_required"] is True
    assert body["token_set"] is True  # 确认 token 已设置，但不暴露明文


def test_auth_status_is_whitelisted_path(server):
    # /api/auth/status 无需 token 即可访问（路径白名单）
    base, app = server
    code, _ = _req(base, "/api/auth/status")
    assert code == 200


def test_protected_endpoint_no_token_401(server):
    base, app = server
    code, body = _req(base, "/api/strategies")
    assert code == 401
    assert "unauthorized" in body.get("error", "")


def test_protected_endpoint_valid_token_200(server):
    base, app = server
    code, body = _req(base, "/api/strategies", token=ENV_TOKEN)
    assert code == 200
    assert isinstance(body.get("items"), list)


def test_protected_endpoint_wrong_token_401(server):
    base, app = server
    code, _ = _req(base, "/api/strategies", token="wrong-token-0123456789abcdef")
    assert code == 401


def test_health_is_whitelisted_without_token(server):
    base, app = server
    code, body = _req(base, "/api/health")
    assert code == 200 and body["ok"] is True


def test_auth_guard_disabled_branch_endpoint(monkeypatch, tmp_path):
    """VIBE_AUTH_DISABLED=1 → /api/auth/status 返回 auth_required=False。"""
    monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
    monkeypatch.setenv("VIBE_AUTH_TOKEN", ENV_TOKEN)
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(tmp_path / "token.txt"))
    app = _load_app_server()
    rails = tmp_path / "runs"
    rails.mkdir(exist_ok=True)
    monkeypatch.setattr(app, "RUNS_D", str(rails))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        code, body = _req(base, "/api/auth/status")
        assert code == 200
        assert body["auth_required"] is False
        # 禁用模式：受保护接口免 token
        code, _ = _req(base, "/api/strategies")
        assert code == 200
    finally:
        srv.shutdown()
        srv.server_close()
