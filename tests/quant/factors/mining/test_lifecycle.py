"""Champion/challenger lifecycle and append-only transition contracts."""
from __future__ import annotations

import sqlite3
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from quant.factors.lifecycle import (
    FactorLifecycleConfig,
    FactorLifecycleManager,
    LifecycleApproval,
    LifecycleTransitionError,
)
from quant.factors.mining.factor_library import (
    FactorFormula,
    FactorLifecycleState,
    FactorMetrics,
    FactorRecord,
    FactorStatus,
    FactorStorage,
)
from quant.factors.mining.factor_library.scheduler import (
    FactorMaintenanceScheduler,
    RevalidationConfig,
)

_WS_TMP = Path(__file__).resolve().parents[4] / ".test_artifacts"
_COUNTER = {"value": 9000}
_T0 = datetime(2026, 1, 1, 9, 0, 0)


@pytest.fixture
def storage():
    _WS_TMP.mkdir(parents=True, exist_ok=True)
    _COUNTER["value"] += 1
    path = _WS_TMP / f"lifecycle_{_COUNTER['value']}.db"
    instance = FactorStorage(str(path))
    yield instance
    instance.close()
    for suffix in ("", "-wal", "-shm"):
        artifact = Path(str(path) + suffix)
        if artifact.exists():
            with suppress(OSError):
                artifact.unlink()


def _approval(scope: str, identifier: str = "approval-1") -> LifecycleApproval:
    return LifecycleApproval(
        approval_id=identifier,
        approved_by="research.reviewer",
        scope=scope,
        approved_at=_T0,
    )


def _record(
    storage: FactorStorage,
    name: str,
    *,
    group: str = "momentum",
    icir: float = 0.4,
    composite_score: float = 0.5,
) -> FactorRecord:
    record = FactorRecord(
        name=name,
        formula=FactorFormula(expression=f"(ts_mean_5 {name})"),
        metrics=FactorMetrics(
            icir=icir,
            ic_std=0.2,
            stability=0.8,
            p_value=0.01,
            composite_score=composite_score,
        ),
        lifecycle_group=group,
    )
    record.update_status()
    storage.save(record)
    return record


def _validate(
    storage: FactorStorage,
    record: FactorRecord,
    fingerprint: str,
    *,
    icir: float | None = None,
    composite_score: float | None = None,
    status: FactorStatus | None = None,
) -> FactorRecord:
    current = storage.get(record.factor_id)
    assert current is not None
    metrics = FactorMetrics(
        ic_mean=0.02,
        ic_std=0.05,
        icir=current.metrics.icir if icir is None else icir,
        stability=0.8,
        p_value=0.01,
        composite_score=(
            current.metrics.composite_score
            if composite_score is None else composite_score
        ),
    )
    storage.append_validation(
        current,
        metrics,
        context="lifecycle-test",
        data_fingerprint=fingerprint,
        provenance={"validation_mode": "panel_rank_ic"},
        forced_status=status,
    )
    record.lifecycle_version = current.lifecycle_version
    record.lifecycle_state = current.lifecycle_state
    record.validation_count = current.validation_count
    record.metrics = current.metrics
    record.status = current.status
    return current


def _simulation(
    storage: FactorStorage,
    manager: FactorLifecycleManager,
    record: FactorRecord,
) -> FactorRecord:
    _validate(storage, record, f"{record.name}-research")
    return manager.transition(
        record.factor_id,
        FactorLifecycleState.SIMULATION,
        reason_code="validation_passed",
        reason="Research validation approved",
        actor="research.reviewer",
        approval=_approval("simulation"),
        now=_T0,
    )


def _active(
    storage: FactorStorage,
    record: FactorRecord,
    *,
    config: FactorLifecycleConfig | None = None,
) -> tuple[FactorLifecycleManager, FactorRecord]:
    manager = FactorLifecycleManager(storage, config)
    simulated = _simulation(storage, manager, record)
    _validate(storage, simulated, f"{record.name}-oos-1")
    _validate(storage, simulated, f"{record.name}-oos-2")
    active = manager.transition(
        record.factor_id,
        FactorLifecycleState.ACTIVE,
        reason_code="observation_passed",
        reason="Simulation observation passed",
        actor="research.reviewer",
        approval=_approval("active"),
        now=_T0 + timedelta(days=21),
    )
    return manager, active


def test_research_cannot_skip_to_active_or_bypass_storage(storage):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.ACTIVE,
            reason_code="observation_passed",
            reason="Illegal shortcut",
            actor="research.reviewer",
            approval=_approval("active"),
        )
    assert error.value.code == "invalid_transition"

    record.lifecycle_state = FactorLifecycleState.ACTIVE
    with pytest.raises(ValueError, match="managed by FactorLifecycleManager"):
        storage.save(record)
    stored = storage.get(record.factor_id)
    assert stored.lifecycle_state == FactorLifecycleState.RESEARCH

    history = manager.history(record.factor_id)
    assert len(history) == 1
    assert history[0]["to_state"] == "research"
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        storage._get_conn().execute(
            "UPDATE factor_lifecycle_history SET reason = 'rewrite' "
            "WHERE factor_id = ?",
            (record.factor_id,),
        )


def test_simulation_requires_validation_and_scoped_approval(storage):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)
    kwargs = {
        "reason_code": "validation_passed",
        "reason": "Research validation approved",
        "actor": "research.reviewer",
        "now": _T0,
    }

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.SIMULATION,
            approval=_approval("simulation"),
            **kwargs,
        )
    assert error.value.code == "validation_required"

    _validate(storage, record, "research-v1")
    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id, FactorLifecycleState.SIMULATION, **kwargs
        )
    assert error.value.code == "approval_required"
    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.SIMULATION,
            approval=_approval("active"),
            **kwargs,
        )
    assert error.value.code == "approval_scope"

    promoted = manager.transition(
        record.factor_id,
        FactorLifecycleState.SIMULATION,
        approval=_approval("simulation"),
        **kwargs,
    )
    assert promoted.lifecycle_state == FactorLifecycleState.SIMULATION
    event = manager.history(record.factor_id)[-1]
    assert event["approval_id"] == "approval-1"
    assert event["approval_scope"] == "simulation"


def test_active_requires_observation_days_and_distinct_new_windows(storage):
    config = FactorLifecycleConfig(
        min_simulation_days=20,
        min_simulation_validations=2,
    )
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage, config)
    simulated = _simulation(storage, manager, record)
    kwargs = {
        "reason_code": "observation_passed",
        "reason": "Simulation observation passed",
        "actor": "research.reviewer",
        "approval": _approval("active"),
    }

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.ACTIVE,
            now=_T0 + timedelta(days=19),
            **kwargs,
        )
    assert error.value.code == "observation_period"

    _validate(storage, simulated, "same-window")
    _validate(storage, simulated, "same-window")
    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.ACTIVE,
            now=_T0 + timedelta(days=20),
            **kwargs,
        )
    assert error.value.code == "observation_validations"

    _validate(storage, simulated, "new-window")
    active = manager.transition(
        record.factor_id,
        FactorLifecycleState.ACTIVE,
        now=_T0 + timedelta(days=20),
        **kwargs,
    )
    assert active.lifecycle_state == FactorLifecycleState.ACTIVE
    event = manager.history(record.factor_id)[-1]
    assert event["evidence"]["observation_days"] == 20.0
    assert event["evidence"]["observation_fingerprints"] == 2


def test_decay_recovery_and_revival_require_fresh_improvement(storage):
    record = _record(storage, "close", icir=0.4)
    manager, active = _active(storage, record)
    observed = manager.transition(
        active.factor_id,
        FactorLifecycleState.OBSERVATION,
        reason_code="decayed",
        reason="Rolling OOS ICIR decayed",
        actor="maintenance.scheduler",
        now=_T0 + timedelta(days=30),
        evidence={"data_fingerprint": "decay-window"},
    )
    kwargs = {
        "reason_code": "recovered",
        "reason": "Fresh OOS recovered",
        "actor": "research.reviewer",
        "approval": _approval("active"),
        "now": _T0 + timedelta(days=31),
    }
    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(observed.factor_id, FactorLifecycleState.ACTIVE, **kwargs)
    assert error.value.code == "recovery_validation"

    _validate(storage, observed, "recovery-window", icir=0.3)
    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(observed.factor_id, FactorLifecycleState.ACTIVE, **kwargs)
    assert error.value.code == "recovery_not_improved"

    _validate(storage, observed, "recovery-window-2", icir=0.6)
    recovered = manager.transition(
        observed.factor_id, FactorLifecycleState.ACTIVE, **kwargs
    )
    assert recovered.lifecycle_state == FactorLifecycleState.ACTIVE

    retired = manager.transition(
        recovered.factor_id,
        FactorLifecycleState.RETIRED,
        reason_code="failed",
        reason="Subsequent validation failed",
        actor="maintenance.scheduler",
        now=_T0 + timedelta(days=40),
    )
    with pytest.raises(LifecycleTransitionError):
        manager.transition(
            retired.factor_id,
            FactorLifecycleState.ACTIVE,
            reason_code="recovered",
            reason="Illegal shortcut",
            actor="research.reviewer",
            approval=_approval("active"),
        )
    _validate(storage, retired, "revival-window", icir=0.7)
    revived = manager.transition(
        retired.factor_id,
        FactorLifecycleState.RESEARCH,
        reason_code="revived",
        reason="New independent validation supports revival",
        actor="research.reviewer",
        approval=_approval("revive"),
        now=_T0 + timedelta(days=41),
    )
    assert revived.lifecycle_state == FactorLifecycleState.RESEARCH
    reason_codes = [
        event["reason_code"] for event in manager.history(record.factor_id)
    ]
    assert reason_codes[-3:] == [
        "recovered",
        "failed",
        "revived",
    ]


def test_manual_archive_requires_scoped_approval(storage):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)
    with pytest.raises(LifecycleTransitionError) as error:
        manager.archive(record.factor_id, reason="No longer maintained", actor="owner")
    assert error.value.code == "approval_required"

    archived = manager.archive(
        record.factor_id,
        reason="No longer maintained",
        actor="owner",
        approval=_approval("retire"),
        now=_T0,
    )
    assert archived.lifecycle_state == FactorLifecycleState.RETIRED
    assert manager.history(record.factor_id)[-1]["reason_code"] == "manual_archive"


def test_champion_replacement_is_atomic_and_requires_positive_increment(storage):
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.4)
    manager, champion = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "shared-oos", composite_score=0.4)
    _validate(storage, challenger, "shared-oos-2", composite_score=0.4)
    _validate(storage, champion, "shared-oos", composite_score=0.5)
    _validate(storage, champion, "shared-oos-2", composite_score=0.5)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="shared-oos-2",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "insufficient_increment"
    stored_champion = storage.get(champion.factor_id)
    stored_challenger = storage.get(challenger.factor_id)
    assert stored_champion.lifecycle_state == FactorLifecycleState.ACTIVE
    assert stored_challenger.lifecycle_state == FactorLifecycleState.SIMULATION

    _validate(storage, challenger, "shared-oos-2", composite_score=0.65)
    replaced, promoted = manager.replace_champion(
        champion.factor_id,
        challenger.factor_id,
        data_fingerprint="shared-oos-2",
        sample_count=20,
        actor="research.reviewer",
        approval=_approval("active"),
        now=_T0 + timedelta(days=21),
    )
    assert replaced.lifecycle_state == FactorLifecycleState.OBSERVATION
    assert promoted.lifecycle_state == FactorLifecycleState.ACTIVE
    events = manager.history(challenger.factor_id)
    assert events[-1]["reason_code"] == "champion_promotion"
    increment = events[-1]["evidence"]["comparison"]["incremental_value"]
    assert increment == pytest.approx(0.15)
    assert manager.history(champion.factor_id)[-1]["reason_code"] == "champion_replaced"


def test_champion_comparison_requires_matching_recent_fingerprint(storage):
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.7)
    manager, champion = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "challenger-oos", composite_score=0.7)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="challenger-oos",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "comparison_fingerprint"


def test_same_group_second_active_needs_replacement_and_versions_are_checked(storage):
    champion = _record(storage, "close")
    challenger = _record(storage, "volume", composite_score=0.8)
    manager, _ = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "challenger-oos-1")
    _validate(storage, challenger, "challenger-oos-2")

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            challenger.factor_id,
            FactorLifecycleState.ACTIVE,
            reason_code="observation_passed",
            reason="Must use champion replacement",
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "champion_exists"

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            challenger.factor_id,
            FactorLifecycleState.RETIRED,
            reason_code="failed",
            reason="Concurrent writer check",
            actor="maintenance.scheduler",
            expected_version=999,
        )
    assert error.value.code == "version_conflict"


def test_scheduler_moves_decayed_active_to_observation(storage, monkeypatch):
    record = _record(storage, "close", icir=0.6)
    _, active = _active(storage, record)
    scheduler = FactorMaintenanceScheduler(
        storage,
        RevalidationConfig(min_samples=1, decay_icir_drop=0.5),
    )
    monkeypatch.setattr(
        scheduler,
        "_compute_panel_metrics",
        lambda *_args: FactorMetrics(
            icir=0.1,
            stability=0.8,
            p_value=0.01,
            n_samples=50,
        ),
    )
    index = pd.date_range("2026-03-01", periods=3)
    panel = {"close": pd.DataFrame(1.0, index=index, columns=["A"])}
    forward = pd.DataFrame(0.01, index=index, columns=["A"])

    updated = scheduler.revalidate_factor(active, panel, forward)

    assert updated.status == FactorStatus.DECAYED
    assert updated.lifecycle_state == FactorLifecycleState.OBSERVATION
    event = FactorLifecycleManager(storage).history(record.factor_id)[-1]
    assert event["reason_code"] == "decayed"
    assert event["actor"] == "maintenance.scheduler"
    assert event["evidence"]["data_fingerprint"]


def test_replay_reconstructs_state_and_rejects_a_broken_history_chain(storage):
    record = _record(storage, "close")
    manager, active = _active(storage, record)

    assert manager.replay(active.factor_id) == FactorLifecycleState.ACTIVE
    events = manager.history(active.factor_id)
    assert [event["version"] for event in events] == [0, 1, 2]

    conn = storage._get_conn()
    conn.execute("DROP TRIGGER factor_lifecycle_history_no_update")
    conn.execute(
        "UPDATE factor_lifecycle_history SET from_state = 'retired' "
        "WHERE factor_id = ? AND version = 2",
        (active.factor_id,),
    )
    conn.commit()

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replay(active.factor_id)
    assert error.value.code == "history_chain"


def test_replay_rejects_summary_state_that_disagrees_with_history(storage):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)
    conn = storage._get_conn()
    conn.execute(
        "UPDATE factors SET lifecycle_state = 'active', lifecycle_version = 9 "
        "WHERE factor_id = ?",
        (record.factor_id,),
    )
    conn.commit()

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replay(record.factor_id)
    assert error.value.code == "history_state"


@pytest.mark.parametrize(
    "status",
    [FactorStatus.FAILED, FactorStatus.ARCHIVED, FactorStatus.PENDING],
)
def test_research_promotion_rejects_ineligible_validation_status(storage, status):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)
    _validate(storage, record, "research-v1", status=status)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.SIMULATION,
            reason_code="validation_passed",
            reason="Attempt to promote an ineligible validation",
            actor="research.reviewer",
            approval=_approval("simulation"),
            now=_T0,
        )
    assert error.value.code == "validation_status"


@pytest.mark.parametrize(
    "status",
    [FactorStatus.FAILED, FactorStatus.ARCHIVED, FactorStatus.PENDING],
)
def test_active_promotion_rejects_ineligible_latest_validation(storage, status):
    record = _record(storage, "close")
    manager = FactorLifecycleManager(storage)
    simulated = _simulation(storage, manager, record)
    _validate(storage, simulated, "oos-1")
    _validate(storage, simulated, "oos-2", status=status)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            record.factor_id,
            FactorLifecycleState.ACTIVE,
            reason_code="observation_passed",
            reason="Attempt to activate an ineligible validation",
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "validation_status"


def test_zero_increment_cannot_replace_champion_with_zero_threshold(storage):
    config = FactorLifecycleConfig(min_champion_increment=0.0)
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.5)
    manager, champion = _active(storage, champion, config=config)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "shared-oos", composite_score=0.5)
    _validate(storage, challenger, "shared-oos-2", composite_score=0.5)
    _validate(storage, champion, "shared-oos", composite_score=0.5)
    _validate(storage, champion, "shared-oos-2", composite_score=0.5)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="shared-oos-2",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "insufficient_increment"
    assert (
        storage.get(champion.factor_id).lifecycle_state
        == FactorLifecycleState.ACTIVE
    )
    assert (
        storage.get(challenger.factor_id).lifecycle_state
        == FactorLifecycleState.SIMULATION
    )


@pytest.mark.parametrize("stale_side", ["champion", "challenger"])
def test_champion_comparison_requires_each_latest_validation_on_shared_window(
    storage, stale_side
):
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.7)
    manager, champion = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "shared-oos", composite_score=0.7)
    _validate(storage, challenger, "shared-oos-2", composite_score=0.7)
    _validate(storage, champion, "shared-oos", composite_score=0.5)
    stale_record = champion if stale_side == "champion" else challenger
    _validate(storage, stale_record, "newer-independent-window")

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="shared-oos",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "comparison_fingerprint"


def test_champion_replacement_rejects_failed_challenger_validation(storage):
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.7)
    manager, champion = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "shared-oos", composite_score=0.7)
    _validate(
        storage,
        challenger,
        "shared-oos-2",
        composite_score=0.7,
        status=FactorStatus.FAILED,
    )
    _validate(storage, champion, "shared-oos-2", composite_score=0.5)

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="shared-oos-2",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "validation_status"


def test_recovery_rejects_failed_latest_validation(storage):
    record = _record(storage, "close", icir=0.4)
    manager, active = _active(storage, record)
    observed = manager.transition(
        active.factor_id,
        FactorLifecycleState.OBSERVATION,
        reason_code="decayed",
        reason="Rolling OOS ICIR decayed",
        actor="maintenance.scheduler",
        now=_T0 + timedelta(days=30),
    )
    _validate(
        storage,
        observed,
        "recovery-window",
        icir=0.6,
        status=FactorStatus.FAILED,
    )

    with pytest.raises(LifecycleTransitionError) as error:
        manager.transition(
            observed.factor_id,
            FactorLifecycleState.ACTIVE,
            reason_code="recovered",
            reason="Attempt to recover with a failed validation",
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=31),
        )
    assert error.value.code == "validation_status"


@pytest.mark.parametrize(
    ("score_side", "score"),
    [
        ("champion", float("nan")),
        ("challenger", float("nan")),
        ("challenger", float("inf")),
    ],
)
def test_champion_comparison_rejects_non_finite_scores(storage, score_side, score):
    champion = _record(storage, "close", composite_score=0.5)
    challenger = _record(storage, "volume", composite_score=0.7)
    manager, champion = _active(storage, champion)
    challenger = _simulation(storage, manager, challenger)
    _validate(storage, challenger, "shared-oos", composite_score=0.7)
    _validate(storage, champion, "shared-oos", composite_score=0.5)
    _validate(
        storage,
        challenger,
        "shared-oos-2",
        composite_score=score if score_side == "challenger" else 0.7,
    )
    _validate(
        storage,
        champion,
        "shared-oos-2",
        composite_score=score if score_side == "champion" else 0.5,
    )

    with pytest.raises(LifecycleTransitionError) as error:
        manager.replace_champion(
            champion.factor_id,
            challenger.factor_id,
            data_fingerprint="shared-oos-2",
            sample_count=20,
            actor="research.reviewer",
            approval=_approval("active"),
            now=_T0 + timedelta(days=21),
        )
    assert error.value.code == "comparison_metrics"
