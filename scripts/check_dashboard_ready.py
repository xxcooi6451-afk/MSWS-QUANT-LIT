#!/usr/bin/env python3
"""Dashboard 第二栈门禁（P4-B 实验栈）。

生产主入口是 ``deploy.app_server``（8899），不是 dashboard。
本脚本在实验启动前检查：依赖齐全 + 拒绝默认弱密钥。

Exit codes:
  0 — 可继续实验启动
  2 — 缺依赖 / 弱密钥 / 不可用（禁止继续）
"""

from __future__ import annotations

import importlib.util
import os
import sys

REQUIRED = ("fastapi", "uvicorn")
WEAK_SECRETS = frozenset(
    {
        "",
        "change-me",
        "change-me-in-production",
        "secret",
        "changeme",
    }
)


def _secret_ok() -> tuple[bool, str]:
    raw = (
        os.environ.get("SECRET_KEY")
        or os.environ.get("VIBE_DASHBOARD_SECRET_KEY")
        or ""
    ).strip()
    if not raw:
        # 未显式设置时，读取 Settings 默认值也会是弱密钥 → 拒绝
        return False, "未设置 SECRET_KEY / VIBE_DASHBOARD_SECRET_KEY（禁止默认弱密钥）"
    if raw.lower() in WEAK_SECRETS or raw == "change-me-in-production":
        return False, f"弱密钥被拒绝: {raw!r}"
    if len(raw) < 32:
        return False, f"SECRET_KEY 长度 {len(raw)} < 32"
    return True, "ok"


def main() -> int:
    print("NOTE: dashboard 为实验栈（P4-B）；生产请用 deploy/prod_start.ps1")

    missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]

    if missing:
        print(
            "ERROR: dashboard 依赖缺失，拒绝启动（避免半启动）。\n"
            f"  缺少: {', '.join(missing)}\n"
            "  安装示例: pip install fastapi uvicorn\n"
            "\n"
            "注意: 本机生产主入口是 deploy（8899），不是 dashboard：\n"
            "  powershell -ExecutionPolicy Bypass -File deploy\\prod_start.ps1\n"
            "  powershell -ExecutionPolicy Bypass -File scripts\\prod_smoke.ps1 "
            "-RequireAuth",
            file=sys.stderr,
        )
        return 2

    ok, reason = _secret_ok()
    if not ok:
        print(
            "ERROR: dashboard 密钥门禁失败。\n"
            f"  {reason}\n"
            "  请设置足够长的环境变量后再启动，例如：\n"
            '  $env:SECRET_KEY = (python -c "import secrets; '
            'print(secrets.token_hex(32))")',
            file=sys.stderr,
        )
        return 2

    print("OK: dashboard deps present (fastapi, uvicorn); secret gate passed")
    print("WARN: 仍为实验栈，勿当作生产 8899 替代品")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
