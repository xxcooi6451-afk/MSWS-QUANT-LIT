#!/usr/bin/env python3
"""One-command deployment with rollback (plan 5.1).

Chain: ``build -> migrate -> rollout -> smoke``. When any step after the
rollout fails, the previous release is restored automatically and the smoke
check is re-run.

Safety: the script is **dry-run by default**. Pass ``--execute`` to actually
run docker/helm. ``--dry-run`` prints the plan as JSON, which is what CI and
the contract tests assert on.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE = "vibe-trading"
HELM_CHART = "helm/vibe-trading"
VALUES_BY_ENV = {
    "staging": "helm/vibe-trading/values-staging.yaml",
    "production": "helm/vibe-trading/values-production.yaml",
}
SMOKE_SCRIPT = "scripts/deploy/smoke.py"
MIGRATE_SCRIPT = "scripts/deploy/migrate.py"


def _step(
    name: str,
    cmd: list[str],
    description: str,
    *,
    enabled: bool = True,
    reason: str | None = None,
) -> dict:
    step = {
        "name": name,
        "cmd": list(cmd),
        "description": description,
        "enabled": enabled,
    }
    if reason:
        step["reason"] = reason
    return step


def _helm_upgrade_cmd(
    release: str, namespace: str, values: str, *, canary: bool
) -> list[str]:
    cmd = [
        "helm", "upgrade", "--install", release, HELM_CHART,
        "-f", values,
        "--namespace", namespace,
        "--create-namespace",
        "--wait",
        "--timeout", "10m",
    ]
    if canary:
        # Argo Rollouts owns the workload; --wait blocks until pods are ready,
        # then the canary-status step tracks step/weight progression.
        cmd += ["--set", "rollout.enabled=true"]
    return cmd


def _build_steps(
    env: str,
    image: str,
    namespace: str,
    release: str,
    values: str,
    smoke_url: str,
    smoke_timeout: float,
    interpreter: str,
    *,
    canary: bool,
) -> list[dict]:
    """Build the ordered build -> migrate -> rollout -> [canary] -> smoke chain."""
    steps = [
        _step(
            "build",
            ["docker", "build", "-t", image, "."],
            "build the production image",
        ),
        _step(
            "migrate",
            [interpreter, MIGRATE_SCRIPT, "--env", env],
            "apply pending migrations (no-op when none are configured)",
        ),
        _step(
            "rollout",
            _helm_upgrade_cmd(release, namespace, values, canary=canary),
            f"roll out release {release} into {namespace}",
        ),
    ]
    if canary:
        steps.append(
            _step(
                "canary-status",
                ["kubectl", "argo", "rollouts", "status", release,
                 "-n", namespace],
                "wait for the canary analysis to promote or abort",
            )
        )
    steps.append(
        _step(
            "smoke",
            [
                interpreter, SMOKE_SCRIPT,
                "--url", smoke_url,
                "--timeout", str(smoke_timeout),
            ],
            "health-check the new release",
        )
    )
    return steps


def _rollback_step(namespace: str, release: str) -> dict:
    return _step(
        "rollback",
        ["helm", "rollback", release, "--namespace", namespace, "--wait"],
        "restore the previous release after a failed smoke check",
    )


def _abort_step(namespace: str, release: str) -> dict:
    return _step(
        "canary-abort",
        ["kubectl", "argo", "rollouts", "abort", release, "-n", namespace],
        "abort the canary before restoring the previous release",
    )


def build_plan(
    env: str = "staging",
    *,
    image: str = "vibe-trading:latest",
    namespace: str = "vibe-trading",
    release: str = DEFAULT_RELEASE,
    smoke_url: str = "http://127.0.0.1:8899",
    smoke_timeout: float = 180.0,
    python: str | None = None,
    canary: bool = False,
) -> dict:
    """Return the ordered deployment plan (no side effects)."""
    values = VALUES_BY_ENV.get(env)
    if values is None:
        raise ValueError(
            f"unknown env {env!r}; expected one of {sorted(VALUES_BY_ENV)}"
        )
    interpreter = python or sys.executable

    plan = {
        "env": env,
        "image": image,
        "namespace": namespace,
        "release": release,
        "smoke_url": smoke_url,
        "values_file": values,
        "canary": canary,
        "steps": _build_steps(
            env, image, namespace, release, values,
            smoke_url, smoke_timeout, interpreter, canary=canary,
        ),
        "rollback": _rollback_step(namespace, release),
    }
    if canary:
        plan["abort"] = _abort_step(namespace, release)
    return plan


def build_rollback_plan(
    env: str = "staging",
    *,
    namespace: str = "vibe-trading",
    release: str = DEFAULT_RELEASE,
    smoke_url: str = "http://127.0.0.1:8899",
    smoke_timeout: float = 180.0,
    python: str | None = None,
    canary: bool = False,
) -> dict:
    """Return a rollback-only plan (restore previous release + re-check)."""
    if env not in VALUES_BY_ENV:
        raise ValueError(
            f"unknown env {env!r}; expected one of {sorted(VALUES_BY_ENV)}"
        )
    interpreter = python or sys.executable
    plan = build_plan(
        env,
        namespace=namespace,
        release=release,
        smoke_url=smoke_url,
        smoke_timeout=smoke_timeout,
        python=interpreter,
        canary=canary,
    )
    verify = _step(
        "smoke",
        [
            interpreter, SMOKE_SCRIPT,
            "--url", smoke_url,
            "--timeout", str(smoke_timeout),
        ],
        "health-check the restored release",
    )
    steps = [plan["abort"], plan["rollback"]] if canary else [plan["rollback"]]
    return {**plan, "steps": steps + [verify]}


def _run(step: dict, *, cwd: Path) -> int:
    if not step.get("enabled", True):
        print(f"[deploy] skip {step['name']}: {step.get('reason', 'disabled')}")
        return 0
    print(f"[deploy] {step['name']}: {' '.join(step['cmd'])}")
    try:
        return subprocess.call(step["cmd"], cwd=str(cwd))
    except FileNotFoundError as exc:
        print(f"[deploy] {step['name']} failed: {exc}", file=sys.stderr)
        return 127


def execute(plan: dict, *, cwd: Path = ROOT, auto_rollback: bool = True) -> int:
    """Run the plan, rolling back when a step after the rollout fails."""
    rolled_out = False
    for step in plan["steps"]:
        code = _run(step, cwd=cwd)
        if code == 0:
            if step["name"] == "rollout":
                rolled_out = True
            continue

        print(
            f"[deploy] step {step['name']} failed with exit code {code}",
            file=sys.stderr,
        )
        if auto_rollback and rolled_out and plan.get("rollback"):
            if plan.get("abort"):
                print(
                    "[deploy] abort canary: " + " ".join(plan["abort"]["cmd"]),
                    file=sys.stderr,
                )
                _run(plan["abort"], cwd=cwd)
            print(
                "[deploy] auto-rollback: " + " ".join(plan["rollback"]["cmd"]),
                file=sys.stderr,
            )
            _run(plan["rollback"], cwd=cwd)
            verify = plan["steps"][-1]
            if verify.get("name") == "smoke":
                _run(verify, cwd=cwd)
        return code
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-command deployment plan")
    parser.add_argument("--env", default="staging", choices=sorted(VALUES_BY_ENV))
    parser.add_argument("--image", default="vibe-trading:latest")
    parser.add_argument("--namespace", default="vibe-trading")
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--smoke-url", default="http://127.0.0.1:8899")
    parser.add_argument("--smoke-timeout", type=float, default=180.0)
    parser.add_argument(
        "--rollback-only", action="store_true", help="only roll back and re-verify"
    )
    parser.add_argument(
        "--canary",
        action="store_true",
        help="deploy with Argo Rollouts canary (rollout.enabled=true) and track promotion",
    )
    parser.add_argument("--no-auto-rollback", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without executing (default)",
    )
    mode.add_argument(
        "--execute", action="store_true", help="actually run docker/helm"
    )
    args = parser.parse_args(argv)

    if args.rollback_only:
        plan = build_rollback_plan(
            args.env,
            namespace=args.namespace,
            release=args.release,
            smoke_url=args.smoke_url,
            smoke_timeout=args.smoke_timeout,
            canary=args.canary,
        )
    else:
        plan = build_plan(
            args.env,
            image=args.image,
            namespace=args.namespace,
            release=args.release,
            smoke_url=args.smoke_url,
            smoke_timeout=args.smoke_timeout,
            canary=args.canary,
        )

    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    return execute(plan, auto_rollback=not args.no_auto_rollback)


if __name__ == "__main__":
    raise SystemExit(main())
