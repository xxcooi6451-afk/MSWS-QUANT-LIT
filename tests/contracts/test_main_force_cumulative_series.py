"""Cumulative-series sorting behavior contract."""

import pytest

from quant.sector.main_force_v2 import compute_cumulative_series


@pytest.mark.parametrize(
    ("sort_by", "expected_codes"),
    [
        (
            "cum_main_flow",
            [f"BK{index:04d}" for index in range(9, -1, -1)],
        ),
        (
            "cum_main_retail_diff",
            [f"BK{index:04d}" for index in range(10)],
        ),
        (
            "cum_mrs",
            [f"BK{index:04d}" for index in range(9, -1, -1)],
        ),
    ],
)
def test_cumulative_series_sorts_by_selected_final_point_metric(
    sort_by, expected_codes
):
    items = [
        {
            "code": f"BK{index:04d}",
            "name": f"Board {index}",
            "type": "industry",
            "amount": 100.0 + index * 20.0,
            "super_inflow": 10.0 + index,
            "big_inflow": 0.0,
            "small_inflow": 20.0 + index * 2.0,
        }
        for index in range(10)
    ]
    daily_data = [{"trade_date": "2026-09-01", "items": items}]

    descending = compute_cumulative_series(daily_data, sort_by=sort_by)
    ascending = compute_cumulative_series(
        daily_data, sort_by=sort_by, ascending=True
    )

    assert [series.board_code for series in descending] == expected_codes
    assert [series.board_code for series in ascending] == list(
        reversed(expected_codes)
    )
