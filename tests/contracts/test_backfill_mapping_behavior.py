"""Behavior contracts for East Money to THS board-name mapping."""

from home.backfill_history import build_mapping


def test_exact_normalized_name_match_wins():
    boards = [{"code": "EM1", "name": "食品饮料行业"}]
    catalog = {"881134": "食品饮料"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "881134"}
    assert unmatched == []


def test_duplicate_normalized_names_use_the_first_catalog_code():
    boards = [{"code": "EM1", "name": "白酒"}]
    catalog = {"881001": "白酒", "881002": "白酒"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "881001"}
    assert unmatched == []


def test_prefix_boundary_match_is_allowed_for_three_character_names():
    boards = [{"code": "EM1", "name": "半导体"}]
    catalog = {"881234": "半导体材料"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "881234"}
    assert unmatched == []


def test_fuzzy_match_requires_ratio_threshold():
    boards = [{"code": "EM1", "name": "abcdefgh"}]
    catalog = {"881234": "abcdefgi"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "881234"}
    assert unmatched == []


def test_alias_is_the_final_fallback():
    boards = [{"code": "EM1", "name": "焦炭Ⅱ"}]
    catalog = {"884015": "完全不同名称"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "884015"}
    assert unmatched == []


def test_unmatched_board_is_reported_without_mapping():
    boards = [
        {"code": "EM1", "name": "matched"},
        {"code": "EM2", "name": "zzzzzzzz"},
    ]
    catalog = {"881001": "matched"}

    mapping, unmatched = build_mapping(boards, catalog)

    assert mapping == {"EM1": "881001"}
    assert unmatched == ["EM2"]
