"""Live compatibility view over the BacktestService namespace."""
from __future__ import annotations

import sys
from typing import Any

from quant.services import backtest_service_runtime_names as _names


class RuntimeView:
    """Resolve patched facade names first, then shared runtime collaborators."""

    def __getattr__(self, name: str) -> Any:
        facade = sys.modules.get("quant.services.backtest_service")
        if facade is not None:
            try:
                return getattr(facade, name)
            except AttributeError:
                pass
        return getattr(_names, name)
