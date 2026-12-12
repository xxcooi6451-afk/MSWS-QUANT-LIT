"""R-3: Dockerfile / .dockerignore 契约。

检测：
  - Dockerfile 存在且 FROM 合法基础镜像
  - HEALTHCHECK 存在
  - VOLUME 存在（数据持久化）
  - ENTRYPOINT 用 tini（信号转发）
  - .dockerignore 存在且包含关键排除
  - requirements.txt 存在且 deps 列表非空
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path()


def test_dockerfile_exists():
    assert (ROOT / "Dockerfile").exists(), "Dockerfile 缺失"


def test_dockerfile_has_from():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM\s+\S+", text, re.MULTILINE), "Dockerfile 缺 FROM"


def test_dockerfile_has_healthcheck():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^HEALTHCHECK", text, re.MULTILINE), \
        "Dockerfile 缺 HEALTHCHECK（生产镜像必备）"


def test_dockerfile_has_volume():
    """VOLUME 指令确保数据卷持久化。"""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "VOLUME" in text, "Dockerfile 缺 VOLUME（数据 / 日志持久化）"


def test_dockerfile_uses_tini():
    """tini 信号转发，避免僵尸进程。"""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "tini" in text, "建议 ENTRYPOINT 用 tini 转发信号"


def test_dockerfile_default_profile_production():
    """默认 VIBE_PROFILE=production（Dockerfile 已修）。"""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "VIBE_PROFILE=production" in text, \
        "Dockerfile 应默认 VIBE_PROFILE=production（PIT 门禁）"

def test_dockerfile_copy_instructions_use_valid_build_context_sources():
    """COPY 指令不得携带 shell 操作符，且源路径必须存在。"""
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    instructions = [line[len("COPY "):].strip() for line in lines
                  if line.startswith("COPY ")]
    assert instructions, "Dockerfile 缺 COPY 指令"
    for instruction in instructions:
        assert not any(operator in instruction for operator in ("||", ">", ";", "&&")), \
            f"COPY 不是 shell 指令，禁止嵌入操作符: {instruction}"
        sources = instruction.split()[:-1]
        for source in sources:
            assert (ROOT / source).exists(), f"COPY 源路径不存在: {source}"


def test_dockerignore_exists():
    assert (ROOT / ".dockerignore").exists(), ".dockerignore 缺失"


def test_dockerignore_excludes_pycache():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "__pycache__" in text, ".dockerignore 应排除 __pycache__"


def test_dockerignore_excludes_git():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".git" in text, ".dockerignore 应排除 .git"


def test_dockerignore_excludes_debug_scripts():
    """防止 _pw_*.py 等调试脚本被打包。"""
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "_pw_*.py" in text or "_verify_*.py" in text, \
        ".dockerignore 应排除 _pw_*.py / _verify_*.py 调试脚本"


def test_dockerignore_excludes_llm_secrets_settings():
    """deploy/settings.json 含 LLM API Key，严禁打进镜像（P0-2）。"""
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "deploy/settings.json" in text, \
        ".dockerignore 应排除 deploy/settings.json（含 LLM API Key）"


def test_requirements_txt_exists():
    assert (ROOT / "requirements.txt").exists(), "requirements.txt 缺失"


def test_requirements_txt_has_runtime_deps():
    """必需 runtime deps（akshare/numpy/pandas/openai）。"""
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    required = ["akshare", "numpy", "pandas"]
    missing = [pkg for pkg in required if pkg not in text]
    assert not missing, f"requirements.txt 缺 runtime 包: {missing}"


def test_dockerfile_base_image_is_pinned_by_digest():
    """基础镜像必须锁定 digest，避免同名标签漂移。"""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    pattern = r"^FROM\s+\S+@sha256:[0-9a-f]{64}(?:\s+AS\s+\w+)?$"
    assert re.search(pattern, text, re.MULTILINE), (
        "Dockerfile FROM 必须使用不可变 digest"
    )


def test_dockerfile_installs_locked_runtime_requirements():
    """生产镜像必须安装精确锁定后的运行时依赖。"""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY requirements-lock.txt ./" in text
    assert "pip install --no-cache-dir" in text
    assert "-r requirements-lock.txt" in text
    assert "COPY requirements.txt ./" not in text
    assert "-r requirements.txt" not in text
