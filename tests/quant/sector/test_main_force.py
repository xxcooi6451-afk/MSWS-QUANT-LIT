from quant.sector.fund_flow import calculate_flow_breakdown


class TestSector:
    def test_flow_breakdown(self):
        result = calculate_flow_breakdown(
            super_inflow=10.0,
            big_inflow=5.0,
            mid_inflow=-5.0,
            small_inflow=-15.0,
        )
        assert result["main_force_inflow"] == 15.0
        assert result["retail_inflow"] == -20.0
        assert result["main_retail_diff"] == 35.0
