"""因子库数据模型

定义因子的核心数据结构，包含：
- 基础信息（表达式、代码、参数）
- 性能指标（ICIR、稳定性、衰减、换手率）
- 有效性状态（强相关、正常、衰减、失效）
- 版本管理和血缘追踪
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable


class FactorStatus(Enum):
    """因子有效性状态"""
    STRONG = "strong"
    VALID = "valid"
    WEAK = "weak"
    DECAYED = "decayed"
    FAILED = "failed"
    PENDING = "pending"
    ARCHIVED = "archived"


class FactorLifecycleState(Enum):
    """Deployment lifecycle, kept separate from validation effectiveness."""

    RESEARCH = "research"
    SIMULATION = "simulation"
    ACTIVE = "active"
    OBSERVATION = "observation"
    RETIRED = "retired"


class FactorCategory(Enum):
    """因子分类"""
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY = "volatility"
    VOLUME_PRICE = "volume_price"
    TREND = "trend"
    REVERSAL = "reversal"
    MACHINE_LEARNED = "machine_learned"
    COMPOSITE = "composite"
    OTHER = "other"


@dataclass
class FactorMetrics:
    """因子性能指标"""
    ic_mean: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    t_stat: float = 0.0
    p_value: float = 1.0
    stability: float = 0.0
    sign_consistency: float = 0.0
    autocorr: float = 0.0
    decay_auc: float = 0.0
    half_life: int = 0
    turnover: float = 1.0
    turnover_capacity: float = 0.0
    tiered_returns: dict[str, float] = field(default_factory=dict[str, float])
    long_short_return: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0
    max_drawdown: float = 0.0
    beta_neutral_ic: float = 0.0
    beta: float = 0.0
    crowding_score: float = 0.0
    composite_score: float = 0.0
    grade: str = "F"
    n_samples: int = 0
    n_assets: int = 0
    date_range: tuple[datetime | None, datetime | None] = field(default_factory=lambda: (None, None))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FactorMetrics':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FactorFormula:
    """因子公式定义"""
    expression: str
    latex: str = ""
    code: str = ""
    dsl_ast: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FactorFormula':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FactorParams:
    """因子参数"""
    template_name: str = ""
    template_params: dict[str, Any] = field(default_factory=dict)
    raw_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FactorParams':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FactorLineage:
    """因子血缘/来源追踪"""
    source: str = "manual"
    parent_ids: list[str] = field(default_factory=list)
    generation: int = 0
    search_id: str = ""
    mutation_type: str = ""
    crossover_parents: list[str] = field(default_factory=list)
    discovery_time: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['discovery_time'] = self.discovery_time.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FactorLineage':
        d = d.copy()
        if 'discovery_time' in d and isinstance(d['discovery_time'], str):
            d['discovery_time'] = datetime.fromisoformat(d['discovery_time'])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FactorRecord:
    """因子完整记录"""
    factor_id: str = ""
    name: str = ""
    formula: FactorFormula = field(default_factory=lambda: FactorFormula(expression=""))
    params: FactorParams = field(default_factory=FactorParams)
    lineage: FactorLineage = field(default_factory=FactorLineage)
    category: FactorCategory = FactorCategory.OTHER
    status: FactorStatus = FactorStatus.PENDING
    lifecycle_state: FactorLifecycleState = FactorLifecycleState.RESEARCH
    lifecycle_version: int = 0
    lifecycle_group: str = ""
    tags: list[str] = field(default_factory=list)
    metrics: FactorMetrics = field(default_factory=FactorMetrics)
    validation_history: list[dict[str, Any]] = field(default_factory=list)
    last_validated: datetime | None = None
    validation_count: int = 0
    usage_count: int = 0
    last_used: datetime | None = None
    portfolio_weights: dict[str, float] = field(default_factory=dict[str, float])
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: str = "system"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.factor_id and self.formula.expression:
            self.factor_id = self._generate_id()

    def _generate_id(self) -> str:
        content = f"{self.formula.expression}|{json.dumps(self.params.template_params, sort_keys=True)}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['formula'] = self.formula.to_dict()
        d['params'] = self.params.to_dict()
        d['lineage'] = self.lineage.to_dict()
        d['metrics'] = self.metrics.to_dict()
        d['category'] = self.category.value
        d['status'] = self.status.value
        d['lifecycle_state'] = self.lifecycle_state.value
        d['created_at'] = self.created_at.isoformat()
        d['updated_at'] = self.updated_at.isoformat()
        if self.last_validated:
            d['last_validated'] = self.last_validated.isoformat()
        if self.last_used:
            d['last_used'] = self.last_used.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FactorRecord':
        d = d.copy()
        d['formula'] = FactorFormula.from_dict(d['formula'])
        d['params'] = FactorParams.from_dict(d['params'])
        d['lineage'] = FactorLineage.from_dict(d['lineage'])
        d['metrics'] = FactorMetrics.from_dict(d['metrics'])
        d['category'] = FactorCategory(d['category'])
        d['status'] = FactorStatus(d['status'])
        if d.get('lifecycle_state'):
            d['lifecycle_state'] = FactorLifecycleState(d['lifecycle_state'])
        d['created_at'] = datetime.fromisoformat(d['created_at'])
        d['updated_at'] = datetime.fromisoformat(d['updated_at'])
        if d.get('last_validated'):
            d['last_validated'] = datetime.fromisoformat(d['last_validated'])
        if d.get('last_used'):
            d['last_used'] = datetime.fromisoformat(d['last_used'])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def update_status(self) -> None:
        m = self.metrics
        # 失效优先判定：ICIR 非正或稳定性极低
        if m.icir <= 0 or m.stability < 0.3:
            self.status = FactorStatus.FAILED
        # 衰减：ICIR 仍为正但衰减过快、稳定性中等
        elif m.decay_auc and m.decay_auc < 0.3 and m.stability < 0.6:
            self.status = FactorStatus.DECAYED
        elif m.icir > 0.5 and m.stability > 0.7 and m.p_value < 0.01:
            self.status = FactorStatus.STRONG
        elif m.icir > 0.15 and m.stability > 0.5 and m.p_value < 0.05:
            self.status = FactorStatus.VALID
        elif m.icir > 0.05:
            self.status = FactorStatus.WEAK
        else:
            self.status = FactorStatus.FAILED
        self.updated_at = datetime.now()

    def add_validation(self, metrics: FactorMetrics, context: str = "") -> None:
        self.validation_history.append({
            "time": datetime.now().isoformat(),
            "metrics": metrics.to_dict(),
            "context": context
        })
        self.metrics = metrics
        self.last_validated = datetime.now()
        self.validation_count += 1
        self.update_status()

    def get_summary(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "name": self.name,
            "expression": self.formula.expression[:100],
            "latex": self.formula.latex[:100],
            "category": self.category.value,
            "status": self.status.value,
            "lifecycle_state": self.lifecycle_state.value,
            "lifecycle_version": self.lifecycle_version,
            "lifecycle_group": self.lifecycle_group,
            "icir": self.metrics.icir,
            "stability": self.metrics.stability,
            "decay_auc": self.metrics.decay_auc,
            "turnover": self.metrics.turnover,
            "composite_score": self.metrics.composite_score,
            "grade": self.metrics.grade,
            "created_at": self.created_at.isoformat(),
            "last_validated": self.last_validated.isoformat() if self.last_validated else None,
            "validation_count": self.validation_count,
            "tags": self.tags,
        }
