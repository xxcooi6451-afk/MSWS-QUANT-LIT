import importlib.util
import os
from pathlib import Path

from deploy.auth import build_guard_from_env

AUTH_ENV_KEYS = ("VIBE_AUTH_DISABLED", "VIBE_AUTH_TOKEN", "VIBE_AUTH_ALLOW_IPS")


def _clear_auth_env():
    for key in AUTH_ENV_KEYS:
        os.environ.pop(key, None)


def test_import_auth_stress_does_not_leak_auth_env():
    saved = {k: os.environ.pop(k, None) for k in AUTH_ENV_KEYS}
    try:
        # tests/stress 是包目录，不能依赖 sys.path 顶级导入；按文件路径加载
        spec = importlib.util.spec_from_file_location(
            "test_auth_stress", Path(__file__).with_name("test_auth_stress.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        leaked = {k: os.environ[k] for k in AUTH_ENV_KEYS if k in os.environ}
        assert not leaked, f"导入 test_auth_stress 后 auth 环境变量泄漏残留: {leaked!r}"
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_default_guard_allows_loopback():
    _clear_auth_env()
    guard = build_guard_from_env()
    assert "127.0.0.1" in guard.allow_ips
    assert guard.is_ip_allowed("127.0.0.1")
    assert guard.is_ip_allowed("::1")


def test_polluted_allow_ips_rejects_loopback():
    _clear_auth_env()
    os.environ["VIBE_AUTH_ALLOW_IPS"] = "  spaced ,  ips "
    try:
        guard = build_guard_from_env()
        assert "127.0.0.1" not in guard.allow_ips
        assert not guard.is_ip_allowed("127.0.0.1")
        assert not guard.is_ip_allowed("::1")
    finally:
        os.environ.pop("VIBE_AUTH_ALLOW_IPS", None)
