"""Tests for the selection-stage tradability filter (pure, zero-network)."""
import numpy as np
import pandas as pd
import pytest

from quant.selection import (
    RejectionReason,
    SelectorConfig,
    StockSelector,
    SymbolSnapshot,
    TradabilityRules,
    classify_symbol,
    filter_tradable,
    is_st_name,
    limit_pct_for_symbol,
)


@pytest.fixture()
def rules():
    return TradabilityRules()


class TestStName:
    @pytest.mark.parametrize("name", ["ST中安", "*ST海航", "退市海润", "st康美"])
    def test_risk_names_detected(self, name):
        assert is_st_name(name) is True

    @pytest.mark.parametrize("name", ["贵州茅台", "宁德时代", ""])
    def test_normal_names_pass(self, name):
        assert is_st_name(name) is False


class TestLimitWidth:
    def test_main_board_default(self):
        assert limit_pct_for_symbol("600519", is_st=False) == 0.10

    def test_star_and_chinext_are_20pct(self):
        assert limit_pct_for_symbol("688981", is_st=False) == 0.20
        assert limit_pct_for_symbol("300750", is_st=False) == 0.20
        assert limit_pct_for_symbol("301251", is_st=False) == 0.20

    def test_bse_is_30pct(self):
        assert limit_pct_for_symbol("830799", is_st=False) == 0.30
        assert limit_pct_for_symbol("430047", is_st=False) == 0.30

    def test_st_is_5pct_even_on_star(self):
        assert limit_pct_for_symbol("688981", is_st=True) == 0.05

    def test_exchange_suffix_is_stripped(self):
        assert limit_pct_for_symbol("300750.SZ", is_st=False) == 0.20


class TestClassifySymbol:
    def test_limit_up_is_rejected(self, rules):
        snap = SymbolSnapshot(name="浦发银行", close=11.0, prev_close=10.0)
        assert classify_symbol("600000", snap, rules) is RejectionReason.LIMIT_UP

    def test_limit_down_is_rejected(self, rules):
        snap = SymbolSnapshot(name="浦发银行", close=9.0, prev_close=10.0)
        assert classify_symbol("600000", snap, rules) is RejectionReason.LIMIT_DOWN

    def test_inside_band_passes(self, rules):
        snap = SymbolSnapshot(name="浦发银行", close=10.3, prev_close=10.0)
        assert classify_symbol("600000", snap, rules) is None

    def test_ten_pct_move_is_not_limit_on_chinext(self, rules):
        """+10% on a 20%-wide board must stay tradable."""
        snap = SymbolSnapshot(name="宁德时代", close=11.0, prev_close=10.0)
        assert classify_symbol("300750", snap, rules) is None

    def test_twenty_pct_move_is_limit_on_chinext(self, rules):
        snap = SymbolSnapshot(name="宁德时代", close=12.0, prev_close=10.0)
        assert classify_symbol("300750", snap, rules) is RejectionReason.LIMIT_UP

    def test_st_flagged_is_rejected(self, rules):
        snap = SymbolSnapshot(name="某公司", st=True, close=10.0, prev_close=10.0)
        assert classify_symbol("600000", snap, rules) is RejectionReason.ST

    def test_paused_is_rejected(self, rules):
        snap = SymbolSnapshot(name="某公司", paused=True)
        assert classify_symbol("600000", snap, rules) is RejectionReason.PAUSED

    def test_low_amount_is_rejected(self, rules):
        snap = SymbolSnapshot(name="某公司", close=10.0, prev_close=10.0, amount=1e6)
        assert classify_symbol("600000", snap, rules) is RejectionReason.LOW_LIQUIDITY

    def test_new_listing_is_rejected(self, rules):
        snap = SymbolSnapshot(
            name="某公司", close=10.0, prev_close=10.0, listing_days=5,
        )
        assert classify_symbol("600000", snap, rules) is RejectionReason.NEW_LISTING

    def test_unknown_price_skips_limit_check(self, rules):
        snap = SymbolSnapshot(name="某公司", close=None, prev_close=None)
        assert classify_symbol("600000", snap, rules) is None

    def test_disabled_rules_skip_checks(self):
        rules = TradabilityRules(
            exclude_st=False, exclude_paused=False,
            exclude_limit_up=False, exclude_limit_down=False,
            min_amount=None, min_listing_days=None,
        )
        snap = SymbolSnapshot(name="ST某", paused=True, close=12.0, prev_close=10.0,
                              amount=0.0, listing_days=0)
        assert classify_symbol("600000", snap, rules) is None


class TestFilterTradable:
    def test_preserves_order_and_reports_reasons(self):
        symbols = ["A", "B", "C", "D"]
        snaps = {
            "A": SymbolSnapshot(name="正常", close=10.2, prev_close=10.0),
            "B": SymbolSnapshot(name="ST某", close=10.0, prev_close=10.0),
            "C": SymbolSnapshot(name="涨停", close=11.0, prev_close=10.0),
            "D": SymbolSnapshot(name="正常2", close=10.0, prev_close=10.0),
        }
        result = filter_tradable(symbols, snaps, TradabilityRules())
        assert result.kept == ["A", "D"]
        assert result.rejected == {
            "B": RejectionReason.ST,
            "C": RejectionReason.LIMIT_UP,
        }
        summary = result.summary()
        assert summary["st"] == 1 and summary["limit_up"] == 1 and summary["kept"] == 2

    def test_missing_snapshot_is_kept(self):
        result = filter_tradable(["A", "ZZZ"], {"A": SymbolSnapshot(name="正常")})
        assert result.kept == ["A", "ZZZ"]

    def test_empty_input(self):
        result = filter_tradable([], {})
        assert result.kept == [] and result.rejected == {}


class TestRuleValidation:
    @pytest.mark.parametrize("kwargs", [
        {"min_amount": -1.0},
        {"min_listing_days": -1},
        {"limit_tolerance": 1.0},
        {"limit_tolerance": -0.1},
    ])
    def test_bad_rules_raise(self, kwargs):
        with pytest.raises(ValueError):
            TradabilityRules(**kwargs)


class TestSelectorIntegration:
    def _panel(self):
        idx = pd.date_range("2024-01-01", periods=60, freq="B")
        rng = np.random.default_rng(3)
        cols = ["A", "B", "C"]
        steps = rng.normal(0, 1, (60, 3)).cumsum(axis=0)
        close = pd.DataFrame(100 + steps, index=idx, columns=cols)
        raw_vol = rng.integers(10**6, 5 * 10**6, (60, 3))
        volume = pd.DataFrame(raw_vol, index=idx, columns=cols)
        return {
            "close": close, "open": close, "high": close + 1, "low": close - 1,
            "volume": volume, "amount": close * volume,
        }

    def test_selector_drops_limit_up_member(self):
        panel = self._panel()
        as_of = str(panel["close"].index[-1].date())
        snaps = {
            "A": SymbolSnapshot(name="正常A"),
            "B": SymbolSnapshot(name="正常B"),
            "C": SymbolSnapshot(name="涨停C", close=11.0, prev_close=10.0),
        }
        selector = StockSelector(SelectorConfig(
            factor_ids=["mom_20"], top_n=3, tradability=TradabilityRules(),
        ))
        result = selector.select(["A", "B", "C"], panel, as_of=as_of, snapshots=snaps)
        assert "C" not in result.targets
        assert result.metadata["tradability"] is not None
        assert result.metadata["tradability"]["limit_up"] == 1

    def test_selector_without_tradability_is_unchanged(self):
        panel = self._panel()
        as_of = str(panel["close"].index[-1].date())
        selector = StockSelector(SelectorConfig(factor_ids=["mom_20"], top_n=3))
        result = selector.select(["A", "B", "C"], panel, as_of=as_of)
        assert result.metadata["tradability"] is None
        assert result.metadata["universe_size"] == 3
