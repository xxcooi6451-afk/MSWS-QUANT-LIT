"""裁判模型登记表：把「模型产物 + 训练切分 + 样本外拦截效果」存成上线凭据。

对标策略侧的 ``validated_registry``：只登记元数据与评估结论，不复制模型权重。
红线（abu 官方文档第 16 节）：登记的前提是**样本外**评估 —— 训练集与测试集
严格分离，且拦截后盈亏确有改善；否则拒绝登记（研究用模型要显式放行，并记为
未认证）。

产物指纹 ``digest`` 用于事后核对「登记时的模型」与「磁盘上实际加载的模型」
是否一致（:meth:`UmpModelRegistry.verify`）。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quant.exceptions import ConfigurationError


def artifact_digest(path: str | Path) -> str:
    """模型产物指纹：文件按内容哈希；目录按相对路径排序后拼接各文件内容。"""
    target = Path(path)
    hasher = hashlib.sha256()
    if target.is_dir():
        files = sorted(item for item in target.rglob("*") if item.is_file())
        for item in files:
            hasher.update(item.relative_to(target).as_posix().encode("utf-8"))
            hasher.update(item.read_bytes())
    elif target.is_file():
        hasher.update(target.read_bytes())
    else:
        raise ConfigurationError(f"裁判模型产物不存在: {target}")
    return hasher.hexdigest()


@dataclass(frozen=True)
class UmpModelRecord:
    """一条裁判模型的登记记录（纯数据，可 JSON 存档）。"""

    name: str
    path: str
    digest: str
    kind: str = "main"            # "main"（单主裁）| "committee"（综合裁决）
    mode: str = "any"
    parts: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    train_size: int = 0
    test_size: int = 0
    out_of_sample: Mapping[str, Any] = field(default_factory=dict)
    improved: bool = False
    notes: str = ""

    @property
    def pnl_delta(self) -> float:
        return float(self.out_of_sample.get("pnl_delta") or 0.0)

    @property
    def block_precision(self) -> float | None:
        value = self.out_of_sample.get("block_precision")
        return None if value is None else float(value)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["parts"] = list(self.parts)
        payload["feature_names"] = list(self.feature_names)
        payload["out_of_sample"] = dict(self.out_of_sample)
        return payload


def build_record(name: str, model_path: str | Path, report: Any = None, *,
                 notes: str = "") -> UmpModelRecord:
    """从模型产物 + （可选的）``UmpValidationReport`` 组装登记记录。

    模型类型/裁决模式/特征名直接读产物；训练切分与样本外指标取自 ``report``
    （即 :func:`quant.ump.training.train_and_validate` 的产出）。
    """
    from .integration import load_ump_model
    from .main import UmpMain

    target = Path(model_path)
    model = load_ump_model(target)
    if isinstance(model, UmpMain):
        kind, mode, parts = "main", "any", ()
    else:
        kind, mode = "committee", model.mode
        parts = tuple(
            label for label, part in
            (("main", model.main), ("edges", model.edges), ("meta", model.meta))
            if part is not None
        )
    return UmpModelRecord(
        name=name, path=str(target), digest=artifact_digest(target),
        kind=kind, mode=mode, parts=parts,
        feature_names=tuple(getattr(model, "feature_names", ()) or ()),
        train_size=int(getattr(report, "train_size", 0) or 0),
        test_size=int(getattr(report, "test_size", 0) or 0),
        out_of_sample=dict(getattr(report, "out_of_sample", {}) or {}),
        improved=bool(getattr(report, "improved", False)),
        notes=notes,
    )


@dataclass
class UmpModelRegistry:
    """只接受在样本外确有改善的裁判模型。"""

    records: dict[str, dict] = field(default_factory=dict)

    def register(self, record: UmpModelRecord, *,
                 allow_unproven: bool = False) -> None:
        """登记；样本外未改善则拒绝（研究用模型需显式 ``allow_unproven``）。"""
        if not record.improved and not allow_unproven:
            raise ConfigurationError(
                f"裁判模型 {record.name!r} 样本外未改善"
                f"（pnl_delta={record.pnl_delta:.4f}），拒绝登记；"
                "确需留档研究模型请显式传 allow_unproven=True"
            )
        self.records[record.name] = {
            "record": {**record.to_dict(), "proven": bool(record.improved)},
        }

    def names(self) -> list[str]:
        return sorted(self.records)

    def find(self, name: str | None, *, path: str | None = None
             ) -> dict[str, Any] | None:
        """按登记名查找；未命中时退化为按产物路径匹配。找不到返回 ``None``。"""
        record = self.records.get(name) if name else None
        if record is None and path is not None:
            record = next(
                (item for item in self.records.values()
                 if (item.get("record") or {}).get("path") == path),
                None,
            )
        return dict(record["record"]) if record else None

    def record_of(self, name: str) -> dict[str, Any]:
        record = self.find(name)
        if record is None:
            raise ConfigurationError(f"未登记的裁判模型: {name}")
        return record

    def summary(self) -> list[dict[str, Any]]:
        """给 API / UI 的精简列表。"""
        out: list[dict[str, Any]] = []
        for name in self.names():
            record = self.records[name]["record"]
            out.append({
                "name": name,
                "path": record.get("path"),
                "kind": record.get("kind"),
                "mode": record.get("mode"),
                "proven": bool(record.get("proven")),
                "improved": bool(record.get("improved")),
                "train_size": record.get("train_size", 0),
                "test_size": record.get("test_size", 0),
                "pnl_delta": (record.get("out_of_sample") or {}).get("pnl_delta"),
                "block_precision": (record.get("out_of_sample") or {}).get(
                    "block_precision"),
            })
        return out

    def verify(self, name: str, path: str | Path | None = None) -> dict[str, Any]:
        """核对登记时的产物指纹与磁盘上的模型是否一致。"""
        payload = self.record_of(name)
        target = Path(path) if path is not None else Path(payload["path"])
        expected = payload.get("digest")
        actual = artifact_digest(target)
        return {"name": name, "path": str(target), "expected": expected,
                "actual": actual, "match": bool(expected) and expected == actual}

    # ── 存档 ────────────────────────────────────────────────────────────

    def dump(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"version": 1, "models": self.records},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> UmpModelRegistry:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ConfigurationError(
                f"不支持的裁判登记表版本: {payload.get('version')}")
        return cls(records=dict(payload.get("models") or {}))


def default_registry_path() -> Path:
    """默认登记表路径（``data/ump/registry.json``）。"""
    return Path(__file__).resolve().parents[2] / "data" / "ump" / "registry.json"


def load_default_registry(
    path: str | Path | None = None,
) -> UmpModelRegistry:
    """读取登记表；文件不存在时返回空表（而非报错）。"""
    target = Path(path) if path is not None else default_registry_path()
    if not target.exists():
        return UmpModelRegistry()
    return UmpModelRegistry.load(target)


def list_registered_models(path: str | Path | None = None) -> list[dict[str, Any]]:
    """列出已登记模型摘要（供 API / UI 使用）。"""
    return load_default_registry(path).summary()


def describe_model(model_path: str | Path,
                   registry_path: str | Path | None = None) -> dict[str, Any]:
    """给某份模型产物出一张**身份卡**：登记名 + 认证状态 + 样本外指标。

    用于把「这次回测用的是哪个模型、它有没有上线凭据」写进回测记录，
    这样导出的单份报告就能自证，不必回头再翻登记表。
    ``artifact_digest`` 始终描述当前产物；已登记模型另附 ``digest_match``，
    用于识别登记后被替换的同路径文件。未登记模型不抛异常。
    """
    target = str(model_path)
    target_path = Path(target)
    actual_digest = artifact_digest(target_path) if target_path.exists() else None
    entry = load_default_registry(registry_path).find(None, path=target)
    if entry is None:
        return {
            "registered": False,
            "path": target,
            "artifact_digest": actual_digest,
        }
    out_of_sample = entry.get("out_of_sample") or {}
    registered_digest = entry.get("digest")
    return {
        "registered": True,
        "path": target,
        "name": entry.get("name"),
        "kind": entry.get("kind"),
        "mode": entry.get("mode"),
        "proven": bool(entry.get("proven")),
        "improved": bool(entry.get("improved")),
        "train_size": entry.get("train_size", 0),
        "test_size": entry.get("test_size", 0),
        "pnl_delta": out_of_sample.get("pnl_delta"),
        "block_precision": out_of_sample.get("block_precision"),
        "digest": registered_digest,
        "artifact_digest": actual_digest,
        "digest_match": bool(registered_digest) and (
            actual_digest == registered_digest
        ),
    }


__all__ = [
    "UmpModelRecord",
    "UmpModelRegistry",
    "artifact_digest",
    "build_record",
    "default_registry_path",
    "describe_model",
    "list_registered_models",
    "load_default_registry",
]
