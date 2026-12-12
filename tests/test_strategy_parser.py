import pytest

from quant.backtest.strategy_parser import StrategyParser
from quant.exceptions import ConfigurationError


@pytest.fixture
def parser():
    return StrategyParser()


class TestParseRule:
    def test_kdj(self, parser):
        rv = parser.parse_rule("KDJ(14) 超买超卖")
        assert rv["type"] == "kdj"
        assert rv["params"] == {"n": 14, "m1": 3, "m2": 3}

    def test_rsi_with_thresholds(self, parser):
        rv = parser.parse_rule("RSI(C,9) 25超卖 75以上卖")
        assert rv["type"] == "rsi"
        assert rv["params"]["n"] == 9
        assert rv["params"]["low"] == 25
        assert rv["params"]["high"] == 75

    def test_boll_with_params(self, parser):
        rv = parser.parse_rule("BOLL(26) K=3 布林通道")
        assert rv["type"] == "boll"
        assert rv["params"] == {"n": 26, "k": 3}

    def test_macd_function_form(self, parser):
        rv = parser.parse_rule("MACD(8,21,5)")
        assert rv["type"] == "macd"
        assert rv["params"] == {"fast": 8, "slow": 21, "sig": 5}

    def test_macd_default_params(self, parser):
        rv = parser.parse_rule("DIF DEA 金叉")
        assert rv["type"] == "macd"
        assert rv["params"] == {"fast": 12, "slow": 26, "sig": 9}

    def test_ma_cross_with_signal(self, parser):
        rv = parser.parse_rule("MA(CLOSE,5) 上穿 MA(CLOSE,20)")
        assert rv["type"] == "ma_cross"
        assert rv["params"] == {"short": 5, "long": 20}
        assert "交叉" in rv["name"]

    def test_ma_without_cross(self, parser):
        rv = parser.parse_rule("MA(C,10) 与 MA(C,30)")
        assert rv["type"] == "ma_cross"
        assert rv["params"] == {"short": 10, "long": 30}

    def test_rule_priority_kdj_over_macd(self, parser):
        rv = parser.parse_rule("KDJ(9) 与 MACD(12,26,9)")
        assert rv["type"] == "kdj"

    def test_no_match_returns_none(self, parser):
        assert parser.parse_rule("随便买点然后卖掉") is None
        assert parser.parse_rule("") is None
        assert parser.parse_rule(None) is None


class TestParseWithFallback:
    def test_rule_first_llm_not_called(self):
        called = []
        parser = StrategyParser(llm=lambda text: called.append(text))
        rv = parser.parse("MA(CLOSE,5) 上穿 MA(CLOSE,20)")
        assert rv["type"] == "ma_cross"
        assert called == []

    def test_llm_fallback_used_on_rule_miss(self):
        parser = StrategyParser(llm=lambda text: '{"name":"测试","type":"rsi","params":{"n":7},"desc":"d"}')
        rv = parser.parse("某种无法规则识别的策略")
        assert rv["type"] == "rsi"
        assert rv["params"] == {"n": 7, "low": 30, "high": 70}

    def test_allow_llm_false_raises(self, parser):
        with pytest.raises(ConfigurationError):
            parser.parse("无法规则识别", allow_llm=False)

    def test_no_llm_registered_raises(self, parser):
        with pytest.raises(ConfigurationError):
            parser.parse("无法规则识别")

    def test_llm_exception_wrapped(self):
        def boom(text):
            raise RuntimeError("upstream down")
        parser = StrategyParser(llm=boom)
        with pytest.raises(ConfigurationError):
            parser.parse("无法规则识别")


class TestNormalizeLlmOutput:
    def test_code_fence_stripped(self):
        rv = StrategyParser.normalize_llm_output("```json\n{\"type\":\"boll\",\"params\":{\"n\":18}}\n```")
        assert rv["type"] == "boll"
        assert rv["params"] == {"n": 18, "k": 2}

    def test_unknown_type_falls_back_to_ma_cross(self):
        rv = StrategyParser.normalize_llm_output('{"type":"weird"}')
        assert rv["type"] == "ma_cross"
        assert rv["params"] == {"short": 5, "long": 20}

    def test_embedded_json_extracted(self):
        rv = StrategyParser.normalize_llm_output('好的: {"type":"kdj","params":{"n":14}} 完')
        assert rv["type"] == "kdj"
        assert rv["params"]["n"] == 14

    def test_unparsable_raises(self):
        with pytest.raises(ConfigurationError):
            StrategyParser.normalize_llm_output("完全不是 JSON 也没有花括号")

    def test_name_fallback_and_defaults(self):
        rv = StrategyParser.normalize_llm_output("{}", fallback_name="回退名")
        assert rv["name"] == "回退名"
        assert rv["desc"] == ""

    def test_params_must_be_numbers_or_default(self):
        rv = StrategyParser.normalize_llm_output('{"type":"ma_cross","params":{"short":"abc","long":30.0}}')
        assert rv["params"] == {"short": 5, "long": 30}
