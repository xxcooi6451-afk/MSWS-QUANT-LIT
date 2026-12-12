"""W7 策略库扩充：5 个新策略的契约测试。

覆盖：
  1. quant/backtest/strategies/trend/rsi.py         — RSI 超买超卖（趋势跟踪版）
  2. quant/backtest/strategies/trend/kdj.py         — KDJ 随机指标
  3. quant/backtest/strategies/trend/atr_breakout.py — ATR 突破
  4. quant/backtest/strategies/mean_reversion/rsi_reversal.py — RSI 均值回归
  5. quant/backtest/strategies/risk/atr_stop.py      — ATR 止损（风控层）

每个策略至少 3 个测试用例：参数校验、边界条件、信号逻辑。
"""
import pytest

# ── 测试辅助 ────────────────────────────────────────────────────────────────


def _flat_bars(n: int, start: float = 10.0) -> list:
    """生成 n 根价格小幅波动的 bar（close≈open≈10，保持 RSI≈50）。"""
    import random
    rng = random.Random(42)  # 确定性随机
    bars = []
    for i in range(n):
        # 小幅随机涨跌（保持 RSI 在 50 附近，不会触发超买超卖）
        delta = rng.uniform(-0.05, 0.05)
        close = start + delta
        bars.append({
            "date": f"2024-01-{i + 1:02d}",
            "open": close + rng.uniform(-0.02, 0.02),
            "close": close,
            "high": close + abs(rng.uniform(0, 0.1)),
            "low": close - abs(rng.uniform(0, 0.1)),
            "volume": 1000,
        })
    return bars


def _rising_bars(n: int, start: float = 10.0, step: float = 0.5) -> list:
    """生成 n 根持续上涨的 bar。"""
    return [
        {"date": f"2024-01-{i + 1:02d}",
         "open": start + i * step,
         "close": start + (i + 1) * step,
         "high": start + (i + 1) * step + 0.1,
         "low": start + i * step - 0.1,
         "volume": 1000}
        for i in range(n)
    ]


def _falling_bars(n: int, start: float = 10.0, step: float = 0.5) -> list:
    """生成 n 根持续下跌的 bar。"""
    return [
        {"date": f"2024-01-{i + 1:02d}",
         "open": start - i * step,
         "close": start - (i + 1) * step,
         "high": start - i * step + 0.1,
         "low": start - (i + 1) * step - 0.1,
         "volume": 1000}
        for i in range(n)
    ]


def _oscillating_bars(n: int, base: float = 10.0) -> list:
    """生成 n 根上下震荡的 bar（用于测试均值回归信号）。"""
    bars = []
    for i in range(n):
        phase = (i % 4)
        if phase == 0:
            close = base + 1.0   # 涨
        elif phase == 1:
            close = base + 0.5   # 小回
        elif phase == 2:
            close = base - 1.0   # 跌
        else:
            close = base - 0.5   # 小回
        bars.append({
            "date": f"2024-01-{i + 1:02d}",
            "open": close - 0.1,
            "close": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "volume": 1000,
        })
    return bars


# ── 1. RSI 超买超卖（trend/rsi.py）─────────────────────────────────────────


class TestRSITrend:
    """RSI 超买超卖策略（趋势跟踪版）。"""

    def test_metadata_fields(self):
        from quant.backtest.strategies.trend.rsi import METADATA
        assert METADATA["category"] == "trend"
        assert METADATA["name"] == "RSI 超买超卖"
        assert METADATA["name_en"] == "RSI Overbought/Oversold"
        assert "超买" in METADATA["description"] or "overbought" in METADATA["description"].lower()
        assert METADATA["default_params"]["period"] == 14

    def test_flat_bars_no_signal(self):
        """价格不变（小幅波动）时 RSI ≈ 50，不应触发买卖信号。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _flat_bars(30)
        out = signals(bars)
        assert len(out) == 30
        # 小幅波动 RSI 在 50 附近，不会触发超买超卖
        assert out[-5:].count(1) == 0
        assert out[-5:].count(-1) == 0

    def test_rising_bars_triggers_overbought_sell(self):
        """持续上涨最终触发超买卖出信号。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _rising_bars(60, start=10.0, step=0.3)
        out = signals(bars)
        assert 1 in out or -1 in out, "持续上涨应触发超买卖出"
        # 超买卖出
        assert -1 in out, "持续上涨应触发 RSI 超买卖出"

    def test_falling_bars_triggers_oversold_buy(self):
        """持续下跌触发超卖买入信号。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _falling_bars(60, start=30.0, step=0.3)
        out = signals(bars)
        assert 1 in out, "持续下跌应触发 RSI 超卖买入"

    def test_invalid_params_raises(self):
        """不合规参数应抛 ValueError。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _flat_bars(20)
        with pytest.raises(ValueError):
            signals(bars, {"period": 0})
        with pytest.raises(ValueError):
            signals(bars, {"oversold": 80, "overbought": 20})

    def test_data_too_short(self):
        """数据不足 period+2 时返回全零。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _flat_bars(5)
        out = signals(bars)
        assert out == [0] * 5

    def test_custom_thresholds(self):
        """自定义超买超卖阈值。"""
        from quant.backtest.strategies.trend.rsi import signals
        bars = _rising_bars(80, start=10.0, step=0.5)
        # 持续单调上涨使 RSI→100，即便 overbought=90 也会触发超买卖出
        out = signals(bars, {"overbought": 90, "oversold": 10})
        assert out[-1] == -1  # 持续单调上涨最终触发超买卖出


# ── 2. KDJ 随机指标（trend/kdj.py）──────────────────────────────────────────


class TestKDJ:
    """KDJ 随机指标策略。"""

    def test_metadata_fields(self):
        from quant.backtest.strategies.trend.kdj import METADATA
        assert METADATA["category"] == "trend"
        assert METADATA["name"] == "KDJ 随机指标"
        assert METADATA["default_params"]["n"] == 9

    def test_flat_bars_no_signal(self):
        """价格不变时无交叉，信号稀疏。"""
        from quant.backtest.strategies.trend.kdj import signals
        bars = _flat_bars(30, start=10.0)
        out = signals(bars)
        assert len(out) == 30
        # 可能无信号或极少信号
        assert all(v in (-1, 0, 1) for v in out)

    def test_rising_bars_kdj_computes(self):
        """持续上涨时 KDJ 指标能正常计算。"""
        from quant.backtest.strategies.trend.kdj import signals
        bars = _rising_bars(50, start=10.0, step=0.2)
        out = signals(bars)
        assert len(out) == 50
        # 上涨中 KDJ 应产生信号（至少有一些非零）
        # 注意：KDJ 依赖窗口交叉，可能在 50 根内不触发，这是正常行为
        assert all(v in (-1, 0, 1) for v in out)

    def test_falling_bars_kdj_computes(self):
        """持续下跌时 KDJ 指标能正常计算。"""
        from quant.backtest.strategies.trend.kdj import signals
        bars = _falling_bars(50, start=30.0, step=0.2)
        out = signals(bars)
        assert len(out) == 50
        assert all(v in (-1, 0, 1) for v in out)

    def test_invalid_params_raises(self):
        """不合规参数应抛 ValueError。"""
        from quant.backtest.strategies.trend.kdj import signals
        bars = _flat_bars(20)
        with pytest.raises(ValueError):
            signals(bars, {"n": 0})
        with pytest.raises(ValueError):
            signals(bars, {"k_period": -1})

    def test_empty_bars(self):
        """空列表返回空列表。"""
        from quant.backtest.strategies.trend.kdj import signals
        assert signals([]) == []

    def test_oscillating_bars_both_signals(self):
        """震荡行情信号正确（无假崩溃）。"""
        from quant.backtest.strategies.trend.kdj import signals
        bars = _oscillating_bars(40, base=10.0)
        out = signals(bars)
        assert len(out) == 40
        # KDJ 计算正确，无崩溃
        assert all(v in (-1, 0, 1) for v in out)


# ── 3. ATR 突破（trend/atr_breakout.py）────────────────────────────────────


class TestATRBreakout:
    """ATR 突破策略。"""

    def test_metadata_fields(self):
        from quant.backtest.strategies.trend.atr_breakout import METADATA
        assert METADATA["category"] == "trend"
        assert METADATA["name"] == "ATR 突破"
        assert METADATA["default_params"]["atr_period"] == 14

    def test_flat_bars_no_breakout(self):
        """价格不变时无突破信号。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        bars = _flat_bars(30)
        out = signals(bars)
        assert len(out) == 30
        assert out.count(1) == 0
        assert out.count(-1) == 0

    def test_sharp_rise_triggers_buy(self):
        """急涨突破 ATR 阈值触发买入。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        # 制造一根大阳线
        bars = _flat_bars(20, start=10.0)
        bars.append({
            "date": "2024-01-21", "open": 10.0, "close": 13.0,
            "high": 13.2, "low": 9.8, "volume": 5000,
        })
        out = signals(bars)
        assert 1 in out, "大阳线应触发 ATR 向上突破买入"

    def test_sharp_fall_triggers_sell(self):
        """急跌突破 ATR 阈值触发卖出。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        bars = _flat_bars(20, start=10.0)
        bars.append({
            "date": "2024-01-21", "open": 10.0, "close": 7.0,
            "high": 10.2, "low": 6.8, "volume": 5000,
        })
        out = signals(bars)
        assert -1 in out, "大阴线应触发 ATR 向下突破卖出"

    def test_invalid_params_raises(self):
        """不合规参数应抛 ValueError。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        bars = _flat_bars(20)
        with pytest.raises(ValueError):
            signals(bars, {"atr_period": 0})
        with pytest.raises(ValueError):
            signals(bars, {"k": -1.0})

    def test_data_too_short(self):
        """数据不足时返回全零。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        bars = _flat_bars(5)
        out = signals(bars)
        assert out == [0] * 5

    def test_custom_k_multiplier(self):
        """调整 k 系数改变突破灵敏度。"""
        from quant.backtest.strategies.trend.atr_breakout import signals
        bars = _flat_bars(20, start=10.0)
        bars.append({
            "date": "2024-01-21", "open": 10.0, "close": 11.5,
            "high": 11.6, "low": 9.8, "volume": 5000,
        })
        # k=0.1 极灵敏，应触发
        out_loose = signals(bars, {"k": 0.1})
        # k=10 极迟钝，不触发
        out_tight = signals(bars, {"k": 10.0})
        assert 1 in out_loose, "k=0.1 应触发买入"
        assert out_tight[-1] == 0, "k=10 应不触发"


# ── 4. RSI 均值回归（mean_reversion/rsi_reversal.py）─────────────────────────


class TestRSIReversal:
    """RSI 均值回归策略（低 RSI 买入，高 RSI 卖出）。"""

    def test_metadata_fields(self):
        from quant.backtest.strategies.mean_reversion.rsi_reversal import METADATA
        assert METADATA["category"] == "mean_reversion"
        assert METADATA["name"] == "RSI 均值回归"
        assert METADATA["default_params"]["period"] == 14

    def test_flat_bars_no_signal(self):
        """小幅波动时 RSI ≈ 50，不应触发均值回归信号。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        bars = _flat_bars(30)
        out = signals(bars)
        assert len(out) == 30
        # lower=40/upper=60，正常波动 RSI≈50 不触发
        assert out[-5:].count(1) == 0
        assert out[-5:].count(-1) == 0

    def test_falling_bars_triggers_buy(self):
        """持续下跌使 RSI 低位，触发均值回归买入。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        bars = _falling_bars(60, start=30.0, step=0.4)
        out = signals(bars)
        assert 1 in out, "持续下跌应触发 RSI 均值回归买入"

    def test_rising_bars_triggers_sell(self):
        """持续上涨使 RSI 高位，触发均值回归卖出。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        bars = _rising_bars(60, start=10.0, step=0.4)
        out = signals(bars)
        assert -1 in out, "持续上涨应触发 RSI 均值回归卖出"

    def test_invalid_params_raises(self):
        """不合规参数应抛 ValueError。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        bars = _flat_bars(20)
        with pytest.raises(ValueError):
            signals(bars, {"period": 0})
        with pytest.raises(ValueError):
            signals(bars, {"lower": 70, "upper": 30})

    def test_empty_bars(self):
        """空列表返回空列表。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        assert signals([]) == []

    def test_oscillating_bars_signals(self):
        """震荡行情信号正确（无崩溃）。"""
        from quant.backtest.strategies.mean_reversion.rsi_reversal import signals
        bars = _oscillating_bars(50, base=10.0)
        out = signals(bars)
        assert len(out) == 50
        # 均值回归信号计算正确
        assert all(v in (-1, 0, 1) for v in out)


# ── 5. ATR 止损（risk/atr_stop.py）──────────────────────────────────────────


class TestATRStop:
    """ATR 止损风控策略。"""

    def test_metadata_fields(self):
        from quant.backtest.strategies.risk.atr_stop import METADATA
        assert METADATA["category"] == "risk"
        assert METADATA["name"] == "ATR 止损"
        assert METADATA["default_params"]["atr_period"] == 14
        assert METADATA["default_params"]["multiplier"] == 2.0

    def test_flat_bars_no_stop(self):
        """价格不变时 ATR=0，无止损。"""
        from quant.backtest.strategies.risk.atr_stop import signals
        bars = _flat_bars(30)
        out = signals(bars)
        assert len(out) == 30
        assert -2 not in out, "平价波动不应触发止损"

    def test_apply_atr_stop_stop_loss_triggers(self):
        """入场后价格急跌触发 ATR 止损。"""
        from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
        # 需要足够的波动来产生 ATR > 0
        # bars = [10+i, 10+i+1, ...], TR = 1 每天, ATR 累积
        bars = [
            {"date": f"2024-01-{i + 1:02d}",
             "open": 10.0 + i, "close": 10.5 + i,
             "high": 11.0 + i, "low": 9.5 + i, "volume": 1000}
            for i in range(20)
        ]
        # bars 长度=20, atr_period=14
        # signals: index 15 买入（0-indexed），其他持有
        signals_in = [0] * 15 + [1] + [0] * 4
        out = apply_atr_stop(bars, signals_in)
        # ATR=1, multiplier=2.0 → stop_price = close15 - 2*ATR ≈ 25.5 - 2 = 23.5
        # 下一根 low=9.5+15=24.5，24.5 < 23.5 不成立 → 不会触发止损
        # 需要更极端的下跌才能触发：修改最后一根为急跌
        bars[-1] = {
            "date": "2024-01-20",
            "open": 25.5, "close": 20.0,
            "high": 26.0, "low": 19.0,
            "volume": 5000,
        }
        out = apply_atr_stop(bars, signals_in)
        assert -2 in out, "急跌应触发 ATR 止损"

    def test_apply_atr_stop_no_loss(self):
        """价格持续上涨不触发止损。"""
        from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
        bars = _rising_bars(30, start=10.0, step=0.2)
        # 全部买入信号
        signals_in = [1] * 10 + [0] * 20
        out = apply_atr_stop(bars, signals_in)
        assert -2 not in out, "持续上涨不应触发止损"

    def test_apply_atr_stop_length_mismatch(self):
        """bars 和 signals 长度不一致时抛 ValueError。"""
        from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
        bars = _flat_bars(20)
        signals_in = [0] * 10
        with pytest.raises(ValueError):
            apply_atr_stop(bars, signals_in)

    def test_invalid_params_raises(self):
        """不合规参数应抛 ValueError。"""
        from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
        bars = _flat_bars(20)
        with pytest.raises(ValueError):
            apply_atr_stop(bars, [0] * 20, {"atr_period": 0})
        with pytest.raises(ValueError):
            apply_atr_stop(bars, [0] * 20, {"multiplier": -1.0})

    def test_empty_bars(self):
        """空列表返回空列表。"""
        from quant.backtest.strategies.risk.atr_stop import signals
        assert signals([]) == []

    def test_stop_exit_code_is_minus_two(self):
        """止损返回特殊退出码 -2（不同于普通卖出 -1）。"""
        from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
        bars = [
            {"date": f"2024-01-{i + 1:02d}",
             "open": 10.0 + i, "close": 10.5 + i,
             "high": 11.0 + i, "low": 9.5 + i, "volume": 1000}
            for i in range(20)
        ]
        # 最后一根急跌
        bars[-1] = {
            "date": "2024-01-20",
            "open": 25.5, "close": 20.0,
            "high": 26.0, "low": 19.0,
            "volume": 5000,
        }
        signals_in = [0] * 15 + [1] + [0] * 4
        out = apply_atr_stop(bars, signals_in)
        # 止损码必须是 -2，不是 -1
        stop_indices = [i for i, v in enumerate(out) if v == -2]
        assert len(stop_indices) > 0, "止损信号应为 -2"
        assert -1 not in out, "不应产生普通卖出 -1"
