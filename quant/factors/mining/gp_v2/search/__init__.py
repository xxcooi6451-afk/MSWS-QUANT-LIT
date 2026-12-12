"""GP v2.0 搜索模块"""

from .base import (
    BaseSearchStrategy,
    CheckpointCallback,
    EarlyStoppingCallback,
    LoggingCallback,
    SearchCallback,
    SearchConfig,
    SearchState,
    create_search_strategy,
)
from .gp_v2_search import (
    NSGA2,
    GeneticOperators,
    GPv2Config,
    GPv2Search,
)
from .moead import (
    MOEAD,
    MOEADConfig,
    MOEADSearch,
)
from .nsga2 import (
    GPv2BackedStrategy,
    NSGA2Search,
)
from .nsga3 import (
    NSGA3,
    NSGA3Config,
    NSGA3Search,
)

__all__ = [
    # base
    'SearchConfig',
    'SearchState',
    'SearchCallback',
    'LoggingCallback',
    'CheckpointCallback',
    'EarlyStoppingCallback',
    'BaseSearchStrategy',
    'create_search_strategy',
    # nsga3
    'NSGA3',
    'NSGA3Config',
    'NSGA3Search',
    # nsga2 (BaseSearchStrategy 适配器)
    'GPv2BackedStrategy',
    'NSGA2Search',
    # moead
    'MOEAD',
    'MOEADConfig',
    'MOEADSearch',
    # gp_v2_search
    'GPv2Config',
    'NSGA2',
    'GeneticOperators',
    'GPv2Search',
]
