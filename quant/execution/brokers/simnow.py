"""Simnow (CTP Simulated) Broker Adapter.

CTP simulation environment for testing.
Uses CTP Simnow servers.
"""
from __future__ import annotations

from typing import Any

from .ctp import CTPBroker


class SimnowBroker(CTPBroker):
    """Simnow (CTP仿真) broker adapter.

    Pre-configured for CTP Simnow simulation environment.
    """

    name = "simnow"
    supports_margin = True
    supports_short = True
    supports_futures = True
    supports_options = True

    # Simnow default configuration
    SIMNOW_MD = "tcp://180.168.146.187:10131"
    SIMNOW_TD = "tcp://180.168.146.187:10130"
    SIMNOW_BROKER = "9999"
    SIMNOW_APP_ID = "simnow_client_test"
    SIMNOW_AUTH_CODE = "0000000000000000"

    def __init__(self, config: dict[str, Any] | None = None):
        # Set Simnow defaults
        simnow_config = {
            "broker_id": "9999",
            "md_address": "tcp://180.168.146.187:10131",
            "td_address": "tcp://180.168.146.187:10130",
            "app_id": "simnow_client_test",
            "auth_code": "0000000000000000",
        }
        if config:
            simnow_config.update(config)
        super().__init__(simnow_config)

    def connect(self) -> bool:
        """Connect to Simnow simulation environment."""
        if not self.user_id or not self.password:
            raise ValueError("Simnow requires user_id and password")

        # Simnow uses same CTP API but different servers
        return super().connect()

    def get_trading_hours(self) -> list[tuple[str, str]]:
        # Same as CTP futures
        return [
            ("09:00", "10:15"),
            ("10:30", "11:30"),
            ("13:30", "15:00"),
            ("21:00", "23:30"),
        ]
