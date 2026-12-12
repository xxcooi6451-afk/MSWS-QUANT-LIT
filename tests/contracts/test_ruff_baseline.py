"""Ruff baseline must exist and be a JSON object."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools import ruff_baseline


def test_ruff_baseline_is_valid_json_object() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (root / "tools" / "ruff_baseline.json").read_text(encoding="utf-8")
    )
    assert isinstance(payload, dict)
    assert payload
    assert all(isinstance(value, int) for value in payload.values())


def test_ruff_baseline_fails_closed_when_ruff_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_ruff(
        *args: object, **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="No module named ruff",
        )

    monkeypatch.setattr(ruff_baseline.subprocess, "run", missing_ruff)

    with pytest.raises(SystemExit, match="No module named ruff"):
        ruff_baseline._run_ruff(["quant"])
