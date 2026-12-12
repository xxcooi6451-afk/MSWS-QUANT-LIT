"""Compatibility alias for the generated Qlib158 factor."""

from quant.factors_zoo.zoo.qlib158.generated import FACTORS

_factor = FACTORS["VSUMN30"]
__alpha_meta__ = _factor.metadata
compute = _factor.compute

__all__ = ["__alpha_meta__", "compute"]
