"""契约：RDS relay 密钥外置（脱敏红线）。

红线：
  1. provider.py 源码中不得出现任何真实 API key 明文。
  2. 未配 env、无 .env 文件时，api_key 为空（宁可判定不可用，绝不兜底硬编码）。
  3. Round 1 安全策略：deploy/.env 默认优先于进程 env，防部署环境污染配置。
  4. deploy/.env 能回填缺失的 env key。
"""
from __future__ import annotations

import importlib
import os

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROVIDER_P = os.path.join(_REPO, "quant", "data", "provider.py")

# 历史上硬编码过的 key 前缀（轮换后也应保持不出现于源码）
_FORBIDDEN = ["tsr_1FjRkziz", "dba548a206a453c1"]
_KEY_VARS = ["RDS_API_KEY", "RDS_PROMAX_API_KEY"]


@pytest.fixture()
def clean_env(monkeypatch, tmp_path):
    for v in _KEY_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("VIBE_ENV_FILE", str(tmp_path / "absent.env"))
    import quant.data.provider as prov
    importlib.reload(prov)
    yield prov
    importlib.reload(prov)


def test_no_hardcoded_keys_in_source():
    src = open(_PROVIDER_P, encoding="utf-8").read()
    for frag in _FORBIDDEN:
        assert frag not in src, f"provider.py 仍含硬编码 key 片段: {frag}"


def test_empty_default_key_marks_unavailable(clean_env):
    for name, cfg in clean_env.DEFAULT_RDS_INSTANCES.items():
        assert cfg["api_key"] == "", f"{name} 不应有兜底 key"
        p = clean_env.build_rds_providers()[name]
        assert p.is_available() is False, f"{name} 无 key 时应判不可用"


def test_env_file_overrides_process_environment(clean_env, monkeypatch, tmp_path):
    env_file = tmp_path / "a.env"
    env_file.write_text("RDS_API_KEY=file_value\n", encoding="utf-8")
    monkeypatch.setenv("VIBE_ENV_FILE", str(env_file))
    monkeypatch.setenv("RDS_API_KEY", "process_value")
    importlib.reload(clean_env)
    assert clean_env.DEFAULT_RDS_INSTANCES["rds"]["api_key"] == "file_value"


def test_env_file_backfills_missing_keys(clean_env, monkeypatch, tmp_path):
    env_file = tmp_path / "b.env"
    env_file.write_text(
        "# comment\nRDS_API_KEY = k_rds\nRDS_PROMAX_API_KEY=k_promax\n",
        encoding="utf-8")
    monkeypatch.setenv("VIBE_ENV_FILE", str(env_file))
    importlib.reload(clean_env)
    cfg = clean_env.DEFAULT_RDS_INSTANCES
    assert cfg["rds"]["api_key"] == "k_rds"
    assert cfg["rds_promax"]["api_key"] == "k_promax"
    providers = clean_env.build_rds_providers()
    assert all(p.is_available() for p in providers.values())
