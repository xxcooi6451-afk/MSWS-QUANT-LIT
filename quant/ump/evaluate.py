"""裁判拦截效果评估。

红线：只用**样本外**数据评估。本模块只做统计，不做训练。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset import TradeSample
    from .main import UmpMain


def evaluate_blocking(samples: Sequence[TradeSample], ump: UmpMain) -> dict:
    """统计拦截效果：拦了多少、拦对多少、误拦损失多少。

    Returns:
        dict，含 total/blocked/correct_blocks/wrong_blocks/blocked_pnl/
        kept_pnl/total_pnl/pnl_delta/block_precision。
    """
    blocked: list[TradeSample] = []
    kept: list[TradeSample] = []
    for sample in samples:
        if ump.decide(sample.features).block:
            blocked.append(sample)
        else:
            kept.append(sample)

    correct = sum(1 for s in blocked if s.label == 0)   # 坏交易被拦 = 拦对
    wrong = sum(1 for s in blocked if s.label == 1)     # 好交易被拦 = 误拦
    blocked_pnl = sum(s.pnl for s in blocked)
    kept_pnl = sum(s.pnl for s in kept)
    total_pnl = sum(s.pnl for s in samples)

    return {
        "total": len(samples),
        "blocked": len(blocked),
        "correct_blocks": correct,
        "wrong_blocks": wrong,
        "blocked_pnl": round(blocked_pnl, 4),
        "kept_pnl": round(kept_pnl, 4),
        "total_pnl": round(total_pnl, 4),
        # 拦截后剩余交易的盈亏 - 全部交易的盈亏 = 拦截带来的净改善
        "pnl_delta": round(kept_pnl - total_pnl, 4),
        "block_precision": (
            round(correct / len(blocked), 4) if blocked else None
        ),
    }
