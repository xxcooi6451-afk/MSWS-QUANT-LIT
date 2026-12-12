"""Template-bridge translation branches the library tests never reach.

Covers the unary-plus prefix, standalone lag tokens, rolling calls without an
explicit window, binary/unknown functions, parameter substitution, and the
parser's error paths.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library.template_bridge import (
    translate_template_expression,
)


def test_parameters_are_substituted():
    assert translate_template_expression("ts_mean(close, n)", {"n": 30}) == \
        "(ts_mean_30 close)"


def test_unary_plus_is_transparent():
    assert translate_template_expression("+ ts_mean(close, 20)") == \
        "(ts_mean_20 close)"


def test_rolling_call_without_window_defaults_to_20():
    assert translate_template_expression("ts_mean(close)") == "(ts_mean_20 close)"


def test_standalone_lag_token_defaults_to_close():
    assert translate_template_expression("{t-5}") == "(ts_delay_5 close)"


def test_lag_reference_keeps_its_feature_name():
    assert translate_template_expression("volume_{t-3}") == "(ts_delay_3 volume)"


def test_non_numeric_window_falls_back_to_20():
    assert translate_template_expression("{t-n}", {"n": "abc"}) == \
        "(ts_delay_20 close)"


def test_binary_functions_translate():
    assert translate_template_expression("max(close, volume)") == "(max close volume)"
    assert translate_template_expression("min(close, volume)") == "(min close volume)"


def test_unknown_function_keeps_its_first_argument():
    assert translate_template_expression("mystery(close, volume)") == "close"


def test_empty_inputs_are_rejected():
    for bad in ["", "   ", None]:
        with pytest.raises(ValueError):
            translate_template_expression(bad)


def test_tokenless_input_is_rejected():
    with pytest.raises(ValueError):
        translate_template_expression("@#$")


def test_trailing_tokens_are_rejected():
    with pytest.raises(ValueError):
        translate_template_expression("close close")


def test_missing_closing_paren_is_rejected():
    with pytest.raises(ValueError):
        translate_template_expression("ts_mean(close, 20")


def test_dangling_operator_is_rejected():
    with pytest.raises(ValueError):
        translate_template_expression("close +")


def test_call_without_separator_is_rejected():
    with pytest.raises(ValueError):
        translate_template_expression("max(close volume)")
