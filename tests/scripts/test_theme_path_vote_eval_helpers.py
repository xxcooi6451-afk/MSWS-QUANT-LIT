"""path_vote 评估辅助逻辑（不依赖 vipdoc）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_PATH = _REPO / "scripts" / "theme_path_vote_eval.py"


def _load():
    spec = importlib.util.spec_from_file_location("theme_path_vote_eval", _PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_theme_match_and_gate_math():
    m = _load()
    assert m._theme_match("短剧游戏", "短剧游戏概念")
    assert m._theme_match("光刻机", "光刻机")
    assert not m._theme_match("家电", "光刻机")

    cmp = m._paired_wins([3, 5, 2, 4, 6], [2, 5, 3, 1, 4])
    assert cmp["n"] == 5
    assert cmp["wins"] == 3
    assert cmp["losses"] == 1
    assert cmp["ties"] == 1
    assert cmp["win_rate"] == 0.6

    assert m._median([1, 3, 2]) == 2.0


def test_path_gate_branches():
    m = _load()

    insufficient, reason = m._path_gate(3.0, 2.0, {"n": 4, "win_rate": 1.0})
    assert not insufficient
    assert reason == "有效对照日不足（n=4<5），禁止并分"

    median_pass, _ = m._path_gate(3.0, 2.0, {"n": 5, "win_rate": 0.4})
    assert median_pass

    win_pass, _ = m._path_gate(1.0, 2.0, {"n": 5, "win_rate": 0.6})
    assert win_pass

    failed, reason = m._path_gate(1.0, 2.0, {"n": 5, "win_rate": 0.4})
    assert not failed
    assert reason == (
        "FAIL：中位数 pv=1.0 vs ov=2.0；胜率=40%（n=5）。禁止写入五维加权。"
    )
