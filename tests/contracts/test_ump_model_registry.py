"""契约：裁判模型登记表（训练切分 + 样本外拦截效果 = 上线凭据）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from quant.exceptions import ConfigurationError
from quant.ump.committee import UmpCommittee
from quant.ump.dataset import TradeSample
from quant.ump.edge import EdgeJudge, EdgeRule
from quant.ump.hierarchy import MetaJudge
from quant.ump.main import UmpConfig
from quant.ump.registry import (
    UmpModelRecord,
    UmpModelRegistry,
    artifact_digest,
    build_record,
    default_registry_path,
    describe_model,
    list_registered_models,
    load_default_registry,
)
from quant.ump.training import train_and_validate


def _dated_samples(n: int = 240) -> list[TradeSample]:
    """好坏交易交替、日期递增：训练/测试两半都含两类样本。"""
    samples: list[TradeSample] = []
    for i in range(n):
        bad = (i % 2 == 1)
        samples.append(TradeSample(
            "AAA", f"2026-{i:04d}", f"2026-{i:04d}-x",
            {"price_rank_20": 0.9 if bad else 0.2, "vol_5": 0.01},
            pnl=-150.0 if bad else 120.0,
            label=0 if bad else 1,
        ))
    return samples


def _trained_model(tmp_path: Path):
    """训练 + 样本外验证，落盘一个主裁模型，返回 (model_path, report)。"""
    model, report = train_and_validate(
        _dated_samples(),
        config=UmpConfig(n_components=2, bad_ratio_threshold=0.6),
    )
    return model.dump(tmp_path / "main.json"), report


def _dump_meta_committee(tmp_path: Path) -> Path:
    rules = [
        EdgeRule(name="a", feature="fa", direction="above", threshold=0.5,
                 bad_ratio=0.5, support=60),
        EdgeRule(name="b", feature="fb", direction="above", threshold=0.5,
                 bad_ratio=0.5, support=60),
    ]
    samples = (
        [TradeSample("AAA", f"b{i}", f"x{i}", {"fa": 1.0, "fb": 1.0}, -9.0, 0)
         for i in range(30)]
        + [TradeSample("AAA", f"ga{i}", f"x{i}", {"fa": 1.0, "fb": 0.0}, 9.0, 1)
           for i in range(30)]
        + [TradeSample("AAA", f"gb{i}", f"x{i}", {"fa": 0.0, "fb": 1.0}, 9.0, 1)
           for i in range(30)]
    )
    committee = UmpCommittee(
        edges=EdgeJudge(rules=rules),
        meta=MetaJudge.fit(samples, rules),
        mode="meta",
    )
    return committee.dump(tmp_path / "combo")


class _StubReport:
    """只测登记逻辑时用的轻量报告桩。"""

    def __init__(self, improved: bool, pnl_delta: float = 0.0):
        self.improved = improved
        self.train_size = 120
        self.test_size = 40
        self.out_of_sample = {"pnl_delta": pnl_delta, "block_precision": 0.5}


# ── 记录组装 ──────────────────────────────────────────────────────────────

def test_build_record_reads_model_and_report_metadata(tmp_path):
    path, report = _trained_model(tmp_path)

    record = build_record("demo", path, report)

    assert record.kind == "main" and record.mode == "any"
    assert record.path == str(path)
    assert record.digest == artifact_digest(path)
    assert record.train_size == report.train_size == 168
    assert record.test_size == report.test_size == 72
    assert record.improved is True
    assert record.pnl_delta > 0
    assert record.feature_names == ("price_rank_20", "vol_5")


def test_build_record_reads_committee_metadata(tmp_path):
    base = _dump_meta_committee(tmp_path)

    record = build_record("combo", base, _StubReport(improved=True, pnl_delta=5.0))

    assert record.kind == "committee"
    assert record.mode == "meta"
    assert record.parts == ("edges", "meta")
    assert record.feature_names == ("fa", "fb")


def test_artifact_digest_is_stable_and_path_sensitive(tmp_path):
    path, _ = _trained_model(tmp_path)

    first = artifact_digest(path)
    second = artifact_digest(path)
    assert first == second

    with pytest.raises(ConfigurationError):
        artifact_digest(tmp_path / "missing.json")


# ── 门禁 ──────────────────────────────────────────────────────────────────

def test_register_rejects_model_without_out_of_sample_improvement(tmp_path):
    path, _ = _trained_model(tmp_path)
    record = build_record("flat", path, _StubReport(improved=False, pnl_delta=0.0))
    registry = UmpModelRegistry()

    with pytest.raises(ConfigurationError) as excinfo:
        registry.register(record)

    assert "样本外未改善" in str(excinfo.value)
    assert registry.names() == []


def test_register_allow_unproven_keeps_research_model(tmp_path):
    path, _ = _trained_model(tmp_path)
    record = build_record("research", path, _StubReport(improved=False))
    registry = UmpModelRegistry()

    registry.register(record, allow_unproven=True)

    assert registry.names() == ["research"]
    assert registry.record_of("research")["proven"] is False
    assert registry.summary()[0]["proven"] is False


def test_register_accepts_improving_model(tmp_path):
    path, report = _trained_model(tmp_path)
    registry = UmpModelRegistry()

    registry.register(build_record("demo", path, report))

    summary = registry.summary()[0]
    assert summary["name"] == "demo"
    assert summary["proven"] is True and summary["improved"] is True
    assert summary["test_size"] == 72
    assert summary["pnl_delta"] > 0
    assert registry.record_of("demo")["digest"] == artifact_digest(path)


# ── 存档 / 读取 / 核对 ────────────────────────────────────────────────────

def test_registry_dump_load_roundtrip(tmp_path):
    path, report = _trained_model(tmp_path)
    registry = UmpModelRegistry()
    registry.register(build_record("demo", path, report, notes="smoke"))
    saved = registry.dump(tmp_path / "registry.json")

    reloaded = UmpModelRegistry.load(saved)

    assert reloaded.names() == ["demo"]
    assert reloaded.record_of("demo") == registry.record_of("demo")
    assert reloaded.record_of("demo")["notes"] == "smoke"


def test_verify_detects_replaced_artifact(tmp_path):
    path, report = _trained_model(tmp_path)
    registry = UmpModelRegistry()
    registry.register(build_record("demo", path, report))

    assert registry.verify("demo")["match"] is True

    # 用「另一份」模型覆盖同一路径 → 指纹必然变化
    other, other_report = train_and_validate(
        _dated_samples(),
        config=UmpConfig(n_components=3, bad_ratio_threshold=0.5),
    )
    other.dump(path)
    assert other_report is not None

    result = registry.verify("demo")
    assert result["match"] is False
    assert result["expected"] != result["actual"]


def test_missing_registry_file_returns_empty(tmp_path):
    registry = load_default_registry(tmp_path / "nope.json")

    assert registry.names() == []
    assert list_registered_models(tmp_path / "nope.json") == []
    assert default_registry_path().parts[-2:] == ("ump", "registry.json")


def test_unknown_model_is_rejected(tmp_path):
    registry = UmpModelRegistry()

    with pytest.raises(ConfigurationError):
        registry.record_of("nope")
    with pytest.raises(ConfigurationError):
        registry.verify("nope")


def test_find_falls_back_to_artifact_path(tmp_path):
    """登记名与磁盘文件名不一致时，仍能按产物路径匹配上。"""
    path, report = _trained_model(tmp_path)
    registry = UmpModelRegistry()
    registry.register(build_record("renamed", path, report))

    assert registry.find("renamed") is not None
    assert registry.find("main", path=str(path)) is not None
    assert registry.find("main", path=str(tmp_path / "other.json")) is None


def test_verify_rejects_missing_artifact(tmp_path):
    record = UmpModelRecord(name="x", path=str(tmp_path / "gone.json"),
                            digest="deadbeef")
    registry = UmpModelRegistry()
    registry.register(record, allow_unproven=True)

    with pytest.raises(ConfigurationError):
        registry.verify("x")


# ── 模型身份卡（写进回测记录 / 报告自证用）────────────────────────────────

def test_describe_model_reports_registry_metadata(tmp_path):
    path, report = _trained_model(tmp_path)
    registry = UmpModelRegistry()
    registry.register(build_record("demo-ump", path, report))
    registry_path = registry.dump(tmp_path / "registry.json")

    card = describe_model(path, registry_path)

    assert card["registered"] is True
    assert card["name"] == "demo-ump"
    assert card["kind"] == "main" and card["mode"] == "any"
    assert card["proven"] is True and card["improved"] is True
    assert card["train_size"] == 168 and card["test_size"] == 72
    assert card["pnl_delta"] > 0 and card["block_precision"] == 1.0
    assert card["digest"] == artifact_digest(path)
    assert card["artifact_digest"] == card["digest"]
    assert card["digest_match"] is True

    path.write_text("{}", encoding="utf-8")
    replaced = describe_model(path, registry_path)
    assert replaced["digest"] == card["digest"]
    assert replaced["artifact_digest"] != card["digest"]
    assert replaced["digest_match"] is False


def test_describe_model_flags_unregistered_artifacts(tmp_path):
    path, report = _trained_model(tmp_path)
    registry_path = UmpModelRegistry().dump(tmp_path / "empty.json")

    card = describe_model(path, registry_path)

    assert card == {
        "registered": False,
        "path": str(path),
        "artifact_digest": artifact_digest(path),
    }
    assert report is not None


def test_describe_model_tolerates_missing_registry(tmp_path):
    path, _ = _trained_model(tmp_path)

    card = describe_model(path, tmp_path / "nope.json")

    assert card["registered"] is False
