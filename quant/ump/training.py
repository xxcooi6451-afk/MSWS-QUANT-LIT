"""裁判训练与**样本外**验证流程。

红线（abu 官方文档第 16 节）：训练集与测试集必须严格分离。
本模块按**时间顺序**切分（绝不打乱），并且评估只在测试集上进行。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from quant.exceptions import ConfigurationError

from .evaluate import evaluate_blocking
from .main import UmpConfig, UmpMain

if TYPE_CHECKING:
    from .dataset import TradeSample


@dataclass(frozen=True)
class UmpValidationReport:
    """训练 + 样本外验证的完整产出。"""

    train_size: int
    test_size: int
    train_bad: int
    test_bad: int
    blocked_clusters: tuple[int, ...]
    out_of_sample: dict

    @property
    def improved(self) -> bool:
        """样本外是否真的改善（拦截后盈亏上升）。"""
        return self.out_of_sample["pnl_delta"] > 0


def split_samples(samples: Sequence[TradeSample], *,
                  train_ratio: float = 0.7
                  ) -> tuple[list[TradeSample], list[TradeSample]]:
    """按开仓日期时间顺序切分，保证测试集完全在训练集之后。"""
    if not 0.0 < train_ratio < 1.0:
        raise ConfigurationError("train_ratio 必须落在 (0, 1)")
    ordered = sorted(samples, key=lambda s: s.entry_date)
    cut = int(len(ordered) * train_ratio)
    if cut == 0 or cut == len(ordered):
        raise ConfigurationError(
            f"样本数 {len(ordered)} 太少，无法按 {train_ratio} 切分"
        )
    return ordered[:cut], ordered[cut:]


def train_and_validate(
    samples: Sequence[TradeSample],
    *,
    config: UmpConfig | None = None,
    train_ratio: float = 0.7,
) -> tuple[UmpMain, UmpValidationReport]:
    """在训练集上训练主裁，在**测试集**上评估拦截效果。"""
    train, test = split_samples(samples, train_ratio=train_ratio)
    model = UmpMain(config)
    model.fit(train)
    report = UmpValidationReport(
        train_size=len(train),
        test_size=len(test),
        train_bad=sum(1 for s in train if s.label == 0),
        test_bad=sum(1 for s in test if s.label == 0),
        blocked_clusters=model.report.blocked_clusters if model.report else (),
        out_of_sample=evaluate_blocking(test, model),
    )
    return model, report
