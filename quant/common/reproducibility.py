"""Reproducibility layer for intelligent components (plan 4.4).

Every intelligent component (LLM factor proposal, GP search, ML training)
should be replayable from its seed plus the fingerprint of its inputs. This
module provides:

* :func:`frame_fingerprint` / :func:`panel_fingerprint` — stable hashes of
  pandas inputs (schema + shape + values, column order independent);
* :func:`set_global_seed` — seed ``random`` / ``numpy`` / ``torch`` together;
* :class:`RunManifest` + :func:`build_manifest` / :func:`save_manifest` /
  :func:`load_manifest` / :func:`verify_manifest` — a portable run record that
  can be stored next to the artifacts and verified later.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

_T = TypeVar("_T")

DEFAULT_RUNS_DIR = "runs"


def canonical_json(payload: Any) -> str:
    """Deterministic JSON rendering used for every hash in this module."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Stable fingerprint of a frame's schema and values."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame_fingerprint expects a DataFrame, got {type(frame)}")

    ordered = frame.reindex(columns=sorted(frame.columns, key=str))
    hashed_values = pd.util.hash_pandas_object(ordered, index=True).to_numpy()
    payload = {
        "shape": list(ordered.shape),
        "columns": [str(column) for column in ordered.columns],
        "dtypes": [str(dtype) for dtype in ordered.dtypes],
        "index_name": str(ordered.index.name) if ordered.index.name else "",
        "values": hashlib.sha256(hashed_values.tobytes()).hexdigest(),
    }
    return _sha256(canonical_json(payload))


def panel_fingerprint(panel: Mapping[str, pd.DataFrame]) -> str:
    """Fingerprint of a ``{name: frame}`` panel (order independent)."""
    fingerprints = {
        str(name): frame_fingerprint(frame) for name, frame in panel.items()
    }
    return _sha256(canonical_json(fingerprints))


def set_global_seed(seed: int) -> None:
    """Seed every RNG the intelligent components use."""
    value = int(seed)
    random.seed(value)
    np.random.seed(value)
    try:  # torch is optional
        import torch

        torch.manual_seed(value)
        if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
            torch.cuda.manual_seed_all(value)
    except Exception:
        pass


class TrialLedger:
    """Thread-safe ledger of unique expression/parameter trials.

    ``n_trials`` counts unique hypotheses for multiple-testing correction;
    ``n_evaluations`` also includes repeated evaluations of the same hypothesis
    across generations. Both numbers are required for an auditable search.
    """

    def __init__(self, trial_family: str):
        self.trial_family = str(trial_family)
        self._trials: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def n_trials(self) -> int:
        return len(self._trials)

    @property
    def n_evaluations(self) -> int:
        return sum(int(item["evaluation_count"]) for item in self._trials.values())

    @staticmethod
    def _merge_hypothesis(
        item: dict[str, Any],
        hypothesis_id: str,
        hypothesis_version: str,
        hypothesis_spec: Mapping[str, Any] | None,
    ) -> None:
        existing_identity = (
            item.get("hypothesis_id"),
            item.get("hypothesis_version"),
        )
        incoming_identity = (str(hypothesis_id), str(hypothesis_version))
        if (
            existing_identity[0] is not None
            and existing_identity != incoming_identity
        ):
            raise ValueError("trial hypothesis identity conflict")
        if hypothesis_spec is not None:
            existing_spec = item.get("hypothesis_spec") or {}
            existing_hash = existing_spec.get("content_hash")
            if (
                existing_hash is not None
                and existing_hash != hypothesis_spec.get("content_hash")
            ):
                raise ValueError("trial hypothesis content conflict")
        item["hypothesis_id"], item["hypothesis_version"] = incoming_identity
        if hypothesis_spec is not None:
            item["hypothesis_spec"] = dict(hypothesis_spec)

    def record(
        self,
        expression: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        source: str = "unknown",
        p_value: float | None = None,
        status: str = "ok",
        canonical: str | None = None,
        ast_hash: str | None = None,
        hypothesis_id: str | None = None,
        hypothesis_version: str | None = None,
        hypothesis_spec: Mapping[str, Any] | None = None,
    ) -> str:
        """Record one actual evaluation and return its stable trial id.

        Canonical identity is optional for legacy/non-AST trials. When it is
        supplied, equivalent expression spellings share a trial while every
        actual evaluation remains included in ``evaluation_count``.
        """
        expr = str(expression)
        params = dict(parameters or {})
        if (canonical is None) != (ast_hash is None):
            raise ValueError("canonical and ast_hash must be supplied together")
        if (hypothesis_id is None) != (hypothesis_version is None):
            raise ValueError(
                "hypothesis_id and hypothesis_version must be supplied together",
            )
        identity = (
            {"ast_hash": ast_hash, "parameters": params}
            if ast_hash is not None
            else {"expression": expr, "parameters": params}
        )
        trial_id = _sha256(canonical_json(identity))[:20]
        with self._lock:
            item = self._trials.get(trial_id)
            if item is None:
                item = {
                    "trial_id": trial_id,
                    "trial_index": len(self._trials),
                    "expression": expr,
                    "parameters": params,
                    "sources": [],
                    "evaluation_count": 0,
                    "p_value": 1.0,
                    "status": status,
                }
                if ast_hash is not None:
                    item["canonical"] = str(canonical)
                    item["ast_hash"] = str(ast_hash)
                if hypothesis_id is not None:
                    item["hypothesis_id"] = str(hypothesis_id)
                    item["hypothesis_version"] = str(hypothesis_version)
                if hypothesis_spec is not None:
                    item["hypothesis_spec"] = dict(hypothesis_spec)
                self._trials[trial_id] = item
            elif hypothesis_id is not None and hypothesis_version is not None:
                self._merge_hypothesis(
                    item,
                    hypothesis_id,
                    hypothesis_version,
                    hypothesis_spec,
                )
            item["evaluation_count"] += 1
            if source and source not in item["sources"]:
                item["sources"].append(str(source))
            if p_value is not None:
                item["p_value"] = float(p_value)
            item["status"] = str(status)
        return trial_id

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            trials = json.loads(canonical_json(list(self._trials.values())))
        return {
            "trial_family": self.trial_family,
            "n_trials": len(trials),
            "n_evaluations": sum(
                int(item["evaluation_count"]) for item in trials
            ),
            "trials": trials,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrialLedger:
        ledger = cls(str(payload.get("trial_family", "unknown")))
        for raw in payload.get("trials", []):
            item = dict(raw)
            trial_id = str(item["trial_id"])
            item["trial_index"] = int(item.get("trial_index", len(ledger._trials)))
            item["evaluation_count"] = int(item.get("evaluation_count", 1))
            item["sources"] = list(item.get("sources", []))
            ledger._trials[trial_id] = item
        return ledger


class HoldoutContaminationError(RuntimeError):
    """Raised when a final holdout is accessed more than once."""


class FinalHoldoutGuard:
    """Persistent, atomic one-shot access guard for a final holdout.

    The access is claimed before user code runs. A failed evaluation therefore
    also blocks retries, since partial results may already have been observed.
    """

    def __init__(self, state_path: Path | str):
        self.state_path = Path(state_path)

    def _write_state(self, payload: Mapping[str, Any]) -> None:
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(dict(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def evaluate_once(self, holdout_id: str, evaluator: Callable[[], _T]) -> _T:
        """Claim ``holdout_id`` and run ``evaluator`` exactly once."""
        if not str(holdout_id):
            raise ValueError("holdout_id is required")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        claim = {
            "holdout_id": str(holdout_id),
            "status": "in_progress",
            "accessed_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            descriptor = os.open(
                self.state_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            )
        except FileExistsError as exc:
            raise HoldoutContaminationError(
                "Final holdout already accessed; repeated evaluation is blocked"
            ) from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(claim, handle, ensure_ascii=False, indent=2)

        try:
            result = evaluator()
        except Exception as exc:
            self._write_state({
                **claim,
                "status": "access_failed",
                "error": str(exc),
            })
            raise
        self._write_state({
            **claim,
            "status": "consumed",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        return result


def code_version() -> dict[str, str]:
    """Identify the code/environment that produced an artifact."""
    try:
        from quant import __version__ as quant_version
    except Exception:  # pragma: no cover - defensive
        quant_version = "unknown"
    return {
        "quant": str(quant_version),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "commit": os.environ.get("GIT_COMMIT", ""),
    }


def runs_dir(root: Path | str | None = None) -> Path:
    """Resolve the artifact/run directory (argument > env > default)."""
    if root is not None:
        return Path(root)
    env = os.environ.get("VIBE_RUNS_DIR")
    return Path(env) if env else Path(DEFAULT_RUNS_DIR)


@dataclass(frozen=True)
class RunManifest:
    """Replayable record of one intelligent-component run."""

    component: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    seed: int | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    artifacts: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=code_version)
    fingerprint_exclude_params: tuple[str, ...] = ()

    @property
    def fingerprint(self) -> str:
        """Identity of reproducible inputs, excluding declared run outputs."""
        reproducible_params = {
            key: value
            for key, value in self.params.items()
            if key not in self.fingerprint_exclude_params
        }
        return _sha256(
            canonical_json(
                {
                    "component": self.component,
                    "seed": self.seed,
                    "inputs": dict(sorted(self.inputs.items())),
                    "params": reproducible_params,
                    "model": self.model,
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "seed": self.seed,
            "inputs": dict(sorted(self.inputs.items())),
            "params": self.params,
            "fingerprint_exclude_params": list(self.fingerprint_exclude_params),
            "model": self.model,
            "artifacts": list(self.artifacts),
            "environment": dict(self.environment),
            "fingerprint": self.fingerprint,
        }


def build_manifest(
    component: str,
    *,
    seed: int | None = None,
    inputs: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    fingerprint_exclude_params: Sequence[str] = (),
    model: str = "",
    artifacts: Sequence[str] = (),
    run_id: str | None = None,
) -> RunManifest:
    """Create a manifest; ``inputs`` maps a name to an already-computed hash."""
    return RunManifest(
        component=component,
        run_id=run_id or uuid.uuid4().hex[:12],
        seed=seed,
        inputs={str(k): str(v) for k, v in (inputs or {}).items()},
        params=dict(params or {}),
        fingerprint_exclude_params=tuple(
            str(name) for name in fingerprint_exclude_params
        ),
        model=model,
        artifacts=[str(a) for a in artifacts],
    )


def save_manifest(manifest: RunManifest, path: Path | str) -> Path:
    """Write the manifest as JSON (parent directories are created)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_manifest(path: Path | str) -> RunManifest:
    """Read a manifest back from disk."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "component" not in payload:
        raise ValueError(f"not a run manifest: {path}")
    return RunManifest(
        component=str(payload["component"]),
        run_id=str(payload.get("run_id", "")),
        created_at=str(payload.get("created_at", "")),
        seed=payload.get("seed"),
        inputs={str(k): str(v) for k, v in (payload.get("inputs") or {}).items()},
        params=dict(payload.get("params") or {}),
        fingerprint_exclude_params=tuple(
            str(name)
            for name in (payload.get("fingerprint_exclude_params") or [])
        ),
        model=str(payload.get("model", "")),
        artifacts=[str(a) for a in (payload.get("artifacts") or [])],
        environment={
            str(k): str(v) for k, v in (payload.get("environment") or {}).items()
        },
    )


def verify_manifest(
    manifest: RunManifest,
    *,
    inputs: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> list[str]:
    """Return human-readable mismatches (empty list means reproducible)."""
    problems: list[str] = []
    if seed is not None and manifest.seed != seed:
        problems.append(f"seed mismatch: manifest={manifest.seed} given={seed}")

    for name, expected in (inputs or {}).items():
        actual = manifest.inputs.get(str(name))
        if actual is None:
            problems.append(f"input not recorded: {name}")
        elif str(expected) != actual:
            problems.append(
                f"input fingerprint mismatch for {name}: "
                f"manifest={actual} given={expected}"
            )

    for name, expected in (params or {}).items():
        actual = manifest.params.get(str(name))
        if actual != expected:
            problems.append(
                f"param mismatch for {name}: manifest={actual!r} given={expected!r}"
            )
    return problems


__all__ = [
    "DEFAULT_RUNS_DIR",
    "RunManifest",
    "canonical_json",
    "frame_fingerprint",
    "panel_fingerprint",
    "set_global_seed",
    "TrialLedger",
    "FinalHoldoutGuard",
    "HoldoutContaminationError",
    "code_version",
    "runs_dir",
    "build_manifest",
    "save_manifest",
    "load_manifest",
    "verify_manifest",
]
