"""极简 env 文件加载（脱敏红线配套）。

- 默认 `.env` 优先；只有显式 allow_override=True 时才保留进程 env。
- 日志只记录键名和掩码值，禁止泄露密钥明文。
- 默认读 <repo>/deploy/.env（已 gitignore）；可用 VIBE_ENV_FILE 改路径。
- 无第三方依赖；格式: KEY=value，支持 # 注释与值两侧引号。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger(__name__)



def load_env_file(path: str | None = None, *, allow_override: bool = False) -> dict[str, str]:
    p = path or os.environ.get("VIBE_ENV_FILE") or str(_REPO_ROOT / "deploy" / ".env")
    out: dict[str, str] = {}
    try:
        with Path(p).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k:
                    out[k] = v
                    if allow_override:
                        os.environ.setdefault(k, v)
                    else:
                        os.environ[k] = v
                    log.info(
                        "env loaded key=%s value=%s",
                        k, "***" if v else "<empty>",
                    )
    except OSError:
        pass
    return out
