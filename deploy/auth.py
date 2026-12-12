"""API 鉴权模块（W3.1 安全加固）。

设计原则：
  1. **最小侵入**：仅在 app_server.py 入口拦截，对静态资源放行
  2. **本地优先**：默认绑定 127.0.0.1（IPv4 + IPv6），防局域网扫描
  3. **Token 机制**：首次启动自动生成随机 token，写入 data/auth_token.txt
  4. **ENV 覆盖**：通过 VIBE_AUTH_TOKEN 注入 CI/CD 场景
  5. **可禁用**：调试场景设 VIBE_AUTH_DISABLED=1 关闭（仅本地开发）

使用方式：
    from deploy.auth import AuthGuard

    guard = AuthGuard(token=..., allow_ips=...)
    if not guard.check(self.headers, self.client_address[0]):
        return self._json({'error': 'unauthorized'}, 401)
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
from collections.abc import Iterable
from pathlib import Path

from quant.common.settings import get_setting

log = logging.getLogger(__name__)


class AuthGuard:
    """HTTP 请求鉴权守卫。

    Attributes:
        token: 当前生效的 Bearer Token（明文比较 + 长度校验）
        allow_ips: 允许的客户端 IP 白名单（空集合表示不限制 IP）
        allow_paths: 路径白名单（不需鉴权的路径前缀）
        disabled: 是否禁用鉴权（仅供本地调试）
    """

    def __init__(
        self,
        token: str,
        allow_ips: Iterable[str] = ("127.0.0.1", "::1"),
        allow_paths: Iterable[str] = (
            "/api/health",
            "/api/auth/status",
            "/api/stockdb/health",
            "/api/stockdb/smoke",
        ),
        disabled: bool = False,
    ) -> None:
        self.token = token
        self.allow_ips = frozenset(allow_ips)
        self.allow_paths = tuple(allow_paths)
        self.disabled = disabled

    def is_path_allowed(self, path: str) -> bool:
        """检查路径是否在白名单（无需鉴权）。

        防路径穿越：规范化路径后再匹配。
        """
        # 规范化路径（去除 ../ 和 ./）
        normalized = self._normalize_path(path)
        # 规范化路径后精确匹配或作为前缀（支持 /api/health/child/path）
        return any(
            normalized == self._normalize_path(p)
            or normalized.startswith(self._normalize_path(p) + '/')
            for p in self.allow_paths
        )

    @staticmethod
    def _normalize_path(path: str) -> str:
        """规范化路径：解析 ../ 和 ./，返回绝对形式."""
        parts = []
        for part in path.split('/'):
            if part == '..' and parts and parts[-1] != '..':
                parts.pop()
            elif part and part != '.':
                parts.append(part)
        return '/' + '/'.join(parts)

    def is_ip_allowed(self, client_ip: str) -> bool:
        """检查客户端 IP 是否在白名单。

        IPv4/IPv6 都接受。空白名单表示不限制。
        """
        if not self.allow_ips:  # 空集合 = 不限制
            return True
        return client_ip in self.allow_ips

    def check_token(self, auth_header: str, cookie_header: str = "") -> bool:
        """校验 Bearer Token（Authorization 头或 auth_token cookie）。

        防时序攻击：用 hmac.compare_digest。

        优先级：Authorization 头 > Cookie（防 CSRF：cookie 来自用户自己，但
        我们用 SameSite=Strict 阻止跨站附加；CSP + SameSite 已经是强约束）。
        """
        # 1) Authorization: Bearer <token>
        if auth_header:
            parts = auth_header.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                presented = parts[1].strip()
                if presented and len(presented) >= 16:
                    if hmac.compare_digest(presented.encode("utf-8"),
                                           self.token.encode("utf-8")):
                        return True
        # 2) Cookie: auth_token=<token>
        if cookie_header:
            for kv in cookie_header.split(";"):
                kv = kv.strip()
                if kv.startswith("auth_token="):
                    presented = kv[len("auth_token="):].strip()
                    if presented and len(presented) >= 16:
                        return hmac.compare_digest(
                            presented.encode("utf-8"),
                            self.token.encode("utf-8"))
        return False

    def check(self, auth_header: str, client_ip: str, path: str,
              cookie_header: str = "") -> bool:
        """主入口：返回 True 表示放行，False 表示 401。

        优先级：disabled > 路径白名单 > IP 白名单 > Token 校验
        Token 校验：Authorization header > Cookie（任一通过即可）
        """
        if self.disabled:
            return True
        if self.is_path_allowed(path):
            return True
        if not self.is_ip_allowed(client_ip):
            log.warning("[auth] rejected: ip=%s not in whitelist", client_ip)
            return False
        if self.check_token(auth_header, cookie_header):
            return True
        log.warning("[auth] rejected: ip=%s invalid token (header_len=%d, cookie=%s)",
                    client_ip, len(auth_header or ""),
                    "yes" if "auth_token=" in cookie_header else "no")
        return False


def generate_token(length: int = 32) -> str:
    """生成随机 Token（URL-safe，48 字符左右）。"""
    return secrets.token_urlsafe(length)


def load_or_create_token(token_file: Path, env_var: str = "VIBE_AUTH_TOKEN") -> str:
    """从 ENV / 文件加载 Token，缺失则自动生成并持久化。

    优先级：ENV > 文件 > 生成新 Token

    安全注意：
        - 文件权限设为 0600（仅当前用户可读写）
        - 生成 Token 时记录日志（不打印明文）
    """
    # 1) ENV 优先
    env_token = get_setting(env_var).strip()
    if env_token:
        log.info("[auth] token loaded from ENV %s (len=%d)", env_var, len(env_token))
        return env_token

    # 2) 文件已存在则读取
    if token_file.exists():
        try:
            saved = token_file.read_text(encoding="utf-8").strip()
            if saved and len(saved) >= 16:
                log.info("[auth] token loaded from file %s", token_file)
                return saved
        except OSError as e:
            log.warning("[auth] failed to read token file: %s", e)

    # 3) 生成新 Token 并写入
    new_token = generate_token()
    try:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(new_token + "\n", encoding="utf-8")
        # POSIX 权限收紧；Windows 上 os.chmod 仅部分支持
        try:
            os.chmod(token_file, 0o600)
        except (OSError, NotImplementedError):
            pass  # Windows 默认 ACL 通常已足够
        log.info("[auth] new token generated and saved to %s", token_file)
        log.info("[auth] *** Token 首次生成，请妥善保管。前端 JS 需通过 X-Auth-Token 头传入。***")
    except OSError as e:
        log.exception("[auth] failed to persist token: %s", e)
        log.warning("[auth] token 仅本次进程有效，重启后会重新生成")

    return new_token


def build_guard_from_env(token_file: Path | None = None) -> AuthGuard:
    """工厂函数：从 ENV + 文件构造 AuthGuard。

    ENV 变量：
        VIBE_AUTH_DISABLED=1  → 禁用鉴权（调试用）
        VIBE_AUTH_ALLOW_IPS   → IP 白名单（逗号分隔，空=不限制）
    """
    if token_file is None:
        token_file = Path(
            get_setting("VIBE_AUTH_TOKEN_FILE", default="deploy/data/auth_token.txt")
        )

    disabled = get_setting("VIBE_AUTH_DISABLED", default="0") == "1"

    allow_ips_env = get_setting("VIBE_AUTH_ALLOW_IPS")
    if allow_ips_env.strip():
        allow_ips = tuple(ip.strip() for ip in allow_ips_env.split(",") if ip.strip())
    else:
        allow_ips = ("127.0.0.1", "::1")  # 本地默认

    token = load_or_create_token(token_file)

    if disabled:
        log.warning("[auth] *** 鉴权已禁用（VIBE_AUTH_DISABLED=1），仅供本地调试 ***")

    return AuthGuard(
        token=token,
        allow_ips=allow_ips,
        disabled=disabled,
    )


def hash_token(token: str) -> str:
    """Token SHA256 哈希（用于日志脱敏，不用于认证）。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
