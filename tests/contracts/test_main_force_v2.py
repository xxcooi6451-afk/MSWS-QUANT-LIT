"""main_force_v2 五级指标链路契约测试。"""
import pytest

from quant.sector.main_force_v2 import (
    Confidence,
    DerivedIndicators,
    FlowScale,
    FundState,
    MainForceEngineV2,
    MRSThresholds,
    PriceMoneyRelation,
    PrimaryData,
    StrengthLevel,
    VolumeState,
    compute_cumulative_series,
    get_scale_level,
    get_strength_level,
    to_ai_summary,
)


def _primary(day="2026-09-01", amount=100.0, pct=4.0,
             super_inflow=3.0, big_inflow=1.0, small_inflow=-1.0):
    return PrimaryData(
        trade_date=day,
        board_code="BK0001",
        board_name="测试板块",
        board_type="industry",
        amount=amount,
        pct=pct,
        super_inflow=super_inflow,
        big_inflow=big_inflow,
        small_inflow=small_inflow,
    )


def test_primary_and_derived_indicators_are_traceable():
    primary = _primary()
    derived = DerivedIndicators(primary)

    assert primary.main_flow == 4.0
    assert primary.retail_flow == -1.0
    assert derived.main_retail_diff == 5.0
    assert derived.mrs == 5.0
    assert derived.intent_flag == "NOT_REAL_INTENT"

    zero = DerivedIndicators(_primary(amount=0.0))
    assert zero.mrs == 0.0


def test_scale_strength_and_mrs_thresholds_are_mutually_exclusive():
    assert get_scale_level(4.0, 100.0) is FlowScale.LARGE
    assert get_scale_level(2.0, 100.0) is FlowScale.MEDIUM
    assert get_scale_level(0.5, 100.0) is FlowScale.LOW
    assert get_scale_level(10.0, 0.0) is FlowScale.LOW

    assert get_strength_level(4.0) is StrengthLevel.HIGH
    assert get_strength_level(-2.0) is StrengthLevel.MEDIUM
    assert get_strength_level(0.5) is StrengthLevel.LOW

    assert MRSThresholds.classify_raw(3.0) == "抢筹"
    assert MRSThresholds.classify_raw(2.9) == "建仓"
    assert MRSThresholds.classify_raw(0.9) == "观望"
    assert MRSThresholds.classify_raw(-1.0) == "出货"


def test_engine_builds_five_level_radar_with_evidence():
    history = [
        _primary("2026-08-29", amount=80.0, pct=3.5),
        _primary("2026-08-30", amount=90.0, pct=3.8),
        _primary("2026-08-31", amount=100.0, pct=3.9),
    ]
    radar = MainForceEngineV2().compute_from_primary(
        _primary("2026-09-01"), history=history)

    assert radar.version == "V2.0"
    assert radar.scale_level is FlowScale.LARGE
    assert radar.strength_level is StrengthLevel.HIGH
    assert radar.interpretation.confidence in (
        Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW)
    assert len(radar.interpretation.evidence) >= 5
    assert all(e.field and e.value for e in radar.interpretation.evidence)
    assert radar.constitution_compliant is True

    summary = to_ai_summary(radar)
    assert summary["【元数据】"]["intent_flag"] == "NOT_REAL_INTENT"
    assert summary["【主散资金差-二级】"]["MRS"] == "5.00"


def test_interpretation_preserves_strong_accumulation_contract():
    history = [
        _primary("2026-08-29", amount=80.0, pct=3.5),
        _primary("2026-08-30", amount=90.0, pct=3.8),
        _primary("2026-08-31", amount=100.0, pct=3.9),
    ]
    interpretation = MainForceEngineV2().compute_from_primary(
        _primary("2026-09-01"), history=history
    ).interpretation

    assert interpretation.fund_state is FundState.STRONG_ACCUM
    assert interpretation.confidence is Confidence.HIGH
    assert [e.field for e in interpretation.evidence] == [
        "MRS", "MAIN_RETAIL_DIFF", "MAIN_FLOW", "CONTINUITY",
        "PRICE_MONEY_RELATION",
    ]
    assert interpretation.warnings == ()


def test_relational_indicators_preserve_price_and_volume_boundaries():
    radar = MainForceEngineV2().compute_from_primary(
        _primary(amount=130.0, pct=3.0),
        history=[_primary("2026-08-31", amount=100.0)],
    )

    assert radar.relational.pct_level == "大涨(≥3%)"
    assert radar.relational.amount_change_pct == 30.0
    assert radar.relational.volume_state is VolumeState.EXPAND
    assert radar.relational.price_money_relation is (
        PriceMoneyRelation.POSITIVE_RESONANCE
    )

    no_history = MainForceEngineV2().compute_from_primary(
        _primary(amount=0.0, pct=0.0)
    ).relational
    assert no_history.amount_change_pct == 0.0
    assert no_history.volume_state is VolumeState.STABLE
    assert no_history.pct_level == "小涨"
    assert no_history.price_money_relation is PriceMoneyRelation.WATCH

    contracted = MainForceEngineV2().compute_from_primary(
        _primary(
            amount=70.0,
            pct=-3.0,
            super_inflow=-1.0,
            big_inflow=-0.5,
            small_inflow=1.0,
        ),
        history=[_primary("2026-08-31", amount=100.0)],
    ).relational
    assert contracted.amount_change_pct == -30.0
    assert contracted.volume_state is VolumeState.CONTRACT
    assert contracted.pct_level == "小跌"
    assert contracted.price_money_relation is (
        PriceMoneyRelation.NEGATIVE_RESONANCE
    )

    zero_previous_amount = MainForceEngineV2().compute_from_primary(
        _primary(
            amount=100.0,
            pct=-4.0,
            super_inflow=-1.0,
            big_inflow=-0.5,
            small_inflow=1.0,
        ),
        history=[_primary("2026-08-31", amount=0.0)],
    ).relational
    assert zero_previous_amount.amount_change_pct == 0.0
    assert zero_previous_amount.pct_level == "大跌(≤-3%)"


@pytest.mark.parametrize(
    ("pct", "super_inflow", "big_inflow", "small_inflow", "expected"),
    [
        (4.0, 1.0, 0.5, 0.0, PriceMoneyRelation.POSITIVE_RESONANCE),
        (0.0, 1.0, 0.5, 0.0, PriceMoneyRelation.WEAK_PRICE_RISE),
        (-1.0, 1.0, 0.5, 0.0, PriceMoneyRelation.CONTRARIAN_INFLOW),
        (-3.0, -1.0, -0.5, 0.0, PriceMoneyRelation.NEGATIVE_RESONANCE),
        (1.0, -1.0, -0.5, 0.0, PriceMoneyRelation.CONTRARIAN_INFLOW),
        (0.0, -1.0, -0.5, 0.0, PriceMoneyRelation.WATCH),
    ],
)
def test_relational_price_money_relation_preserves_priority_contract(
    pct, super_inflow, big_inflow, small_inflow, expected
):
    relational = MainForceEngineV2().compute_from_primary(
        _primary(
            pct=pct,
            super_inflow=super_inflow,
            big_inflow=big_inflow,
            small_inflow=small_inflow,
        )
    ).relational

    assert relational.price_money_relation is expected


def test_cumulative_series_includes_current_day_in_mrs_average():
    daily_data = [
        {
            "trade_date": "2026-09-01",
            "items": [{
                "code": "BK0001", "name": "测试板块", "type": "industry",
                "amount": 100.0, "super_inflow": 1.0, "big_inflow": 0.0,
                "small_inflow": 0.0,
            }],
        },
        {
            "trade_date": "2026-09-02",
            "items": [{
                "code": "BK0001", "name": "测试板块", "type": "industry",
                "amount": 100.0, "super_inflow": 3.0, "big_inflow": 0.0,
                "small_inflow": 0.0,
            }],
        },
    ]

    series = compute_cumulative_series(daily_data, sort_by="cum_mrs")

    assert len(series) == 1
    assert series[0].points[0].cum_mrs == 1.0
    assert series[0].points[1].cum_mrs == 2.0
    assert series[0].total_mrs_avg == 1.5
    assert series[0].peak_date == "2026-09-02"
    assert series[0].valley_date == "2026-09-01"


def test_cumulative_series_sorts_by_requested_cumulative_metric():
    daily_data = [
        {
            "trade_date": "2026-09-01",
            "items": [
                {
                    "code": "BK0001", "name": "低流入", "type": "industry",
                    "amount": 100.0, "super_inflow": 1.0, "big_inflow": 0.0,
                    "small_inflow": 0.0,
                },
                {
                    "code": "BK0002", "name": "高流入", "type": "industry",
                    "amount": 100.0, "super_inflow": 3.0, "big_inflow": 0.0,
                    "small_inflow": 0.0,
                },
            ],
        }
    ]

    descending = compute_cumulative_series(daily_data, sort_by="cum_main_flow")
    ascending = compute_cumulative_series(
        daily_data, sort_by="cum_main_flow", ascending=True
    )

    assert [series.board_code for series in descending] == ["BK0002", "BK0001"]
    assert [series.board_code for series in ascending] == ["BK0001", "BK0002"]


def test_engine_single_day_confidence_is_degraded_and_warned():
    radar = MainForceEngineV2().compute_from_primary(_primary())
    assert radar.temporal.continuity == "单日"
    assert radar.interpretation.confidence is not Confidence.HIGH
    assert any("单日信号" in warning for warning in radar.interpretation.warnings)


def _mrs_history(values):
    return [
        _primary(
            f"2026-08-{20 + index:02d}",
            super_inflow=value,
            big_inflow=0.0,
            small_inflow=0.0,
        )
        for index, value in enumerate(values)
    ]


def test_temporal_windows_use_sorted_history_and_preserve_sums():
    radar = MainForceEngineV2().compute_from_primary(
        _primary("2026-09-01", super_inflow=9.0, big_inflow=0.0, small_inflow=0.0),
        history=_mrs_history([1.0, 2.0, 3.0, 4.0, 5.0]),
    )

    assert radar.temporal.current_mrs == 9.0
    assert radar.temporal.mrs_3d_avg == 4.0
    assert radar.temporal.mrs_5d_avg == 3.0
    assert radar.temporal.mrs_10d_avg == 3.0
    assert radar.temporal.flow_3d_sum == 12.0
    assert radar.temporal.flow_5d_sum == 15.0


@pytest.mark.parametrize(
    ("history_mrs", "trend", "continuity"),
    [
        ([1.0, 2.0], "加速", "持续"),
        ([2.0, 1.0], "减速", "持续"),
        ([1.0, 1.2], "平稳", "持续"),
        ([1.0, -1.0, 1.0], "加速", "反复"),
    ],
)
def test_temporal_trend_and_continuity_preserve_thresholds(history_mrs, trend, continuity):
    temporal = MainForceEngineV2().compute_from_primary(
        _primary("2026-09-01"), history=_mrs_history(history_mrs)
    ).temporal

    assert temporal.mrs_trend == trend
    assert temporal.continuity == continuity


def test_temporal_without_history_falls_back_to_current_day():
    temporal = MainForceEngineV2().compute_from_primary(
        _primary("2026-09-01", super_inflow=6.0, big_inflow=0.0, small_inflow=0.0)
    ).temporal

    assert temporal.current_mrs == 6.0
    assert temporal.mrs_3d_avg == 6.0
    assert temporal.mrs_5d_avg == 6.0
    assert temporal.mrs_10d_avg == 6.0
    assert temporal.flow_3d_sum == 6.0
    assert temporal.flow_5d_sum == 6.0
    assert temporal.mrs_trend == "单日"
    assert temporal.continuity == "单日"
