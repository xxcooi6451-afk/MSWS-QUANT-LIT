"""P0-1: 秘密卫生契约（auth token 不得以明文扩散）。

契约：
  1. 生产 auth token（ENV VIBE_AUTH_TOKEN 或 deploy/data/auth_token.txt）
     的明文不得出现在仓库任何其他文件（脚本/文档/配置均禁止）。
  2. 已知会硬编码凭据的调试脚本模式不得存在于工作区：
     deploy/radar_dbg_*.py / deploy/radar_verify_*.py / .tmp_az_*.py
  3. 秘密类文件的 .gitignore 规则不得回退（回归护栏）。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOKEN_FILE = ROOT / "deploy" / "data" / "auth_token.txt"

_EXCLUDE_DIRS = {
    ".git", "__pycache__", "node_modules", "dist", ".venv",
    ".pytest_cache", "htmlcov", ".mypy_cache", ".ruff_cache",
    ".headcheck", "backups", "home", "bk_cache", "logs", "run_payloads",
}
_SCAN_EXTS = {
    ".py", ".js", ".ts", ".vue", ".json", ".md", ".txt", ".sh", ".ps1",
    ".bat", ".cfg", ".ini", ".yaml", ".yml", ".toml", ".html", ".css",
    ".csv", ".env", ".sql",
}
_MAX_BYTES = 512_000


def _live_token() -> str | None:
    env = os.environ.get("VIBE_AUTH_TOKEN")
    if env:
        return env.strip()
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    return None


def _iter_scan_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in _EXCLUDE_DIRS]
        for name in filenames:
            fp = Path(dirpath) / name
            if fp == TOKEN_FILE:
                continue
            if fp.suffix.lower() not in _SCAN_EXTS:
                continue
            try:
                if fp.stat().st_size > _MAX_BYTES:
                    continue
            except OSError:
                continue
            yield fp


def test_live_token_not_leaked_in_any_file():
    token = _live_token()
    if not token:
        pytest.skip("无运行期 token（ENV 与文件均缺），跳过明文扫描")
    needle = token.encode("utf-8")
    hits = [str(fp.relative_to(ROOT)) for fp in _iter_scan_files()
            if needle in fp.read_bytes()]
    assert not hits, f"生产 token 明文出现在: {hits}"


def test_known_credential_debug_scripts_absent():
    patterns = [
        "deploy/radar_dbg_*.py",
        "deploy/radar_verify_*.py",
        ".tmp_az_*.py",
    ]
    present = [p for p in patterns if list(ROOT.glob(p))]
    assert not present, f"含硬编码凭据的调试脚本应删除: {present}"


def test_secret_files_stay_gitignored():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    required = [
        "deploy/settings.json",
        "deploy/data/auth_token.txt",
        "backups/",
        "deploy/radar_dbg_*.py",
        "deploy/radar_verify_*.py",
        ".tmp_az_*",
    ]
    missing = [rule for rule in required if rule not in text]
    assert not missing, f".gitignore 缺少秘密类排除规则: {missing}"
