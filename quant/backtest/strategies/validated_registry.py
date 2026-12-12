"""已通过有效性验证的策略注册表。

阶段 5 的 ``require_valid()`` 是显式调用；本模块把它变成**关卡**：
策略只有在携带「通过验证」的报告时才能入库，且入库的是**可重建的描述符**
（注册键 + 参数），而不是函数对象 —— 因此可以 JSON 存档、跨进程复现。

覆盖范围：买入/卖出因子的注册键、参数、资金权重、方向，以及**仓位策略**
（策略级 ``sizing`` 与买入因子级 ``EntrySpec.sizing``）都可存档；
``adaptive`` / ``overlays`` / ``selection`` / ``slippage`` 是函数或外部对象，
无法 JSON 化，因此不在描述符内（重建后需由调用方重新装配）。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quant.exceptions import ConfigurationError

from .adapters import make_entry, make_exit
from .spec import EntrySpec, ExitSpec, SizingSpec, StrategySpec


def key_of(signals: Any) -> str:
    """把信号函数反查到注册名（策略必须是注册表里的函数）。"""
    from .registry import STRATEGIES

    for key, fn in STRATEGIES.items():
        if fn is signals:
            return key
    raise ConfigurationError("该信号函数未注册，无法生成可存档的描述符")


@dataclass(frozen=True)
class ExitDescriptor:
    key: str
    params: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None

    def to_spec(self) -> ExitSpec:
        return make_exit(self.key, dict(self.params), name=self.name)


@dataclass(frozen=True)
class EntryDescriptor:
    key: str
    params: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None
    weight: float = 1.0
    direction: float = 1.0
    private_exits: tuple[ExitDescriptor, ...] = ()
    #: 该买入因子的仓位策略（纯数据，可 JSON 存档）；``None`` 表示继承策略级。
    sizing: Mapping[str, Any] | None = None

    def to_spec(self) -> EntrySpec:
        return make_entry(
            self.key, dict(self.params), name=self.name, weight=self.weight,
            direction=self.direction,
            private_exits=tuple(e.to_spec() for e in self.private_exits),
            sizing=(SizingSpec(**dict(self.sizing)) if self.sizing else None),
        )


@dataclass(frozen=True)
class StrategyDescriptor:
    """可 JSON 存档的策略描述符。"""

    name: str
    style: str
    entries: tuple[EntryDescriptor, ...]
    exits: tuple[ExitDescriptor, ...] = ()
    sizing: Mapping[str, Any] | None = None
    cash: float = 1_000_000.0

    @classmethod
    def from_spec(cls, spec: StrategySpec) -> StrategyDescriptor:
        return cls(
            name=spec.name, style=spec.style,
            entries=tuple(
                EntryDescriptor(
                    key=key_of(entry.signals), params=dict(entry.params),
                    name=entry.name, weight=entry.weight,
                    direction=entry.direction,
                    private_exits=tuple(
                        ExitDescriptor(key=key_of(x.signals),
                                       params=dict(x.params), name=x.name)
                        for x in entry.private_exits
                    ),
                    sizing=(asdict(entry.sizing)
                            if entry.sizing is not None else None),
                ) for entry in spec.entries
            ),
            exits=tuple(
                ExitDescriptor(key=key_of(x.signals), params=dict(x.params),
                               name=x.name)
                for x in spec.exits
            ),
            sizing=(asdict(spec.sizing) if spec.sizing is not None else None),
            cash=spec.cash,
        )

    def to_spec(self) -> StrategySpec:
        sizing = SizingSpec(**dict(self.sizing)) if self.sizing else None
        return StrategySpec(
            name=self.name, style=self.style,
            entries=tuple(e.to_spec() for e in self.entries),
            exits=tuple(x.to_spec() for x in self.exits),
            sizing=sizing, cash=self.cash,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["entries"] = [dict(e) for e in payload["entries"]]
        return payload


@dataclass
class ValidatedStrategyRegistry:
    """只接受通过验证的策略。"""

    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def register(self, descriptor: StrategyDescriptor,
                 report: Any) -> None:
        """入库；报告未通过则拒绝（并给出全部失败原因）。"""
        if report is None or not getattr(report, "passed", False):
            from quant.backtest.strategy_validation import require_valid

            require_valid(report)          # 抛 ConfigurationError 并列出原因
            raise ConfigurationError("策略未通过有效性验证，拒绝入库")
        self.records[descriptor.name] = {
            "descriptor": descriptor.to_dict(),
            "report": report.to_dict(),
        }

    def names(self) -> list[str]:
        return sorted(self.records)

    def report_of(self, name: str) -> dict[str, Any]:
        record = self.records.get(name)
        if record is None:
            raise ConfigurationError(f"未注册的策略: {name}")
        return dict(record["report"])

    def build(self, name: str) -> StrategySpec:
        record = self.records.get(name)
        if record is None:
            raise ConfigurationError(f"未注册的策略: {name}")
        payload = record["descriptor"]
        return StrategyDescriptor(
            name=payload["name"], style=payload["style"],
            entries=tuple(
                EntryDescriptor(
                    key=e["key"], params=e.get("params") or {},
                    name=e.get("name"), weight=e.get("weight", 1.0),
                    direction=e.get("direction", 1.0),
                    private_exits=tuple(
                        ExitDescriptor(key=x["key"], params=x.get("params") or {},
                                       name=x.get("name"))
                        for x in (e.get("private_exits") or ())
                    ),
                    sizing=e.get("sizing"),
                ) for e in payload["entries"]
            ),
            exits=tuple(
                ExitDescriptor(key=x["key"], params=x.get("params") or {},
                               name=x.get("name"))
                for x in (payload.get("exits") or ())
            ),
            sizing=payload.get("sizing"),
            cash=payload.get("cash", 1_000_000.0),
        ).to_spec()

    # ── 存档 ────────────────────────────────────────────────────────────

    def dump(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"version": 1, "strategies": self.records},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> ValidatedStrategyRegistry:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ConfigurationError(f"不支持的注册表版本: {payload.get('version')}")
        return cls(records=dict(payload.get("strategies") or {}))

    @classmethod
    def from_validations(
        cls, entries: Sequence[tuple[StrategySpec, Any]],
    ) -> ValidatedStrategyRegistry:
        """批量入库；任一未通过都会抛出并拒绝整批。"""
        registry = cls()
        for spec, report in entries:
            registry.register(StrategyDescriptor.from_spec(spec), report)
        return registry


def default_registry_path() -> Path:
    """默认策略注册表存档路径（``data/strategies/validated.json``）。"""
    return Path(__file__).resolve().parents[3] / "data" / "strategies" / "validated.json"


def load_default_registry(path: str | Path | None = None) -> ValidatedStrategyRegistry:
    """读取注册表；文件不存在时返回空注册表（而非报错）。"""
    target = Path(path) if path is not None else default_registry_path()
    if not target.exists():
        return ValidatedStrategyRegistry()
    return ValidatedStrategyRegistry.load(target)


def list_assembled_strategies(path: str | Path | None = None) -> list[dict[str, Any]]:
    """列出已装配并通过验证的策略摘要（供 UI 下拉使用）。"""
    registry = load_default_registry(path)
    out: list[dict[str, Any]] = []
    for name in registry.names():
        descriptor = registry.records[name]["descriptor"]
        out.append({
            "name": name,
            "style": descriptor.get("style"),
            "entries": [e.get("name") or e.get("key")
                        for e in descriptor.get("entries", ())],
            "exits": [x.get("name") or x.get("key")
                      for x in descriptor.get("exits", ())],
            "sizing": descriptor.get("sizing"),
            #: 买入因子级的定量覆盖：{因子名: sizing 字典}
            "entry_sizing": {
                (e.get("name") or e.get("key")): e["sizing"]
                for e in descriptor.get("entries", ()) if e.get("sizing")
            },
            "passed": bool(registry.records[name]["report"].get("passed")),
        })
    return out


def build_assembled_strategy(name: str,
                             path: str | Path | None = None) -> StrategySpec:
    """按名称重建一条已装配的策略；未注册则抛 ConfigurationError。"""
    return load_default_registry(path).build(name)
