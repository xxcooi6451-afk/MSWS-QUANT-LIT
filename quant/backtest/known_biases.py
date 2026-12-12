"""已知偏差清单（round10 阶段 3.3 / R4 P2-08）。

R4 P2-08：回测报告页脚无已知偏差清单（涨跌停/T+1/滑点/分红）。
round10 验收标准：所有回测输出含 `KnownBiases` 结构化段落。
纯函数模块：无 I/O、无引擎依赖——backtest_service 三处 rec
（单标的/组合/双轨）各一行接线，quant/backtest/report.py 页脚文案与此对齐。
"""
from __future__ import annotations

from typing import Any

# 已知偏差（与 report.py 页脚"已知偏差与局限"5 条对齐；round10 阶段 3.3）
_KNOWN_BIASES: tuple[tuple[str, str], ...] = (
    ("clearing_risk",
     "末日信号若因数据尽头无法成交，会记为 cancelled（reason=end_of_data），"
     "不计入成交；实际交易中可能面临强平或隔夜风险。"),
    ("t_plus_1",
     "引擎默认 enforce_t1=False（当日买入可卖）；生产若启用 T+1，"
     "会导致当日回转受限，收益偏高。"),
    ("slippage_model",
     "默认 fixed 固定滑点；未启用动态冲击模型（sqrt_impact + 波动率溢价），"
     "大单成交成本被低估。layered 模型的波动率溢价已支持 prev_bar 参数"
     "（消除当日 high/low 前视），调用方传入前一日 bar 即可。"),
    ("dividend_adjustment",
     "复权因子仅作前复权价格序列；分红再投资、配股缴款、拆分对持仓的"
     "现金流影响未建模（CorporateAction enabled=False）。"),
    ("price_limit",
     "涨跌停板（PriceLimitPolicy）已默认启用：涨停买不进、跌停卖不出，"
     "宽度按板块自适应（主板 10% / 科创创业 20% / 北交所 30%）。"
     "仅当调用方显式关闭该策略、或未提供标的代码以致无法判定板块时才不建模，"
     "此时回测可能在涨停买不到、跌停卖不出的价格成交，收益被高估。"),
)


def build_known_biases(slippage_rate: float | None = None) -> dict[str, Any]:
    """返回结构化已知偏差清单（纯函数，无 I/O）。

    键契约（round10 阶段 3.3）：5 个固定子键，各含非空 note；
    slippage_model 附加 rate 反映当次回测的实际滑点费率。
    """
    biases: dict[str, Any] = {key: {"note": note} for key, note in _KNOWN_BIASES}
    if slippage_rate is not None:
        biases["slippage_model"]["rate"] = float(slippage_rate)
    return biases
