"""One command for the three numbers we actually optimise against.

Writes a baseline JSON (with the machine profile that produced it) and can
diff a later run against it, so "did this get slower" is a fact rather than an
impression.  Runs everything as subprocesses so a warm interpreter cannot hide
import cost, and takes the best of N because this box is shared with other
work (measured swings of 4x on the same commit).

Usage::

    python scripts/bench_all.py                 # measure + write baseline
    python scripts/bench_all.py --compare       # measure + diff vs baseline
    python scripts/bench_all.py --repeat 3
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs" / "audit" / "perf_baseline.json"

IMPORT_TARGETS = (
    "quant",
    "quant.factors_zoo.evaluation.parallel",
    "quant.factors.mining.factor_library.auto_mining",
)

MINING_ARGS = ("--population", "100", "--generations", "10",
               "--depth", "5", "--assets", "50", "--days", "400")


def _python() -> str:
    return sys.executable


def _time_import(module: str) -> float:
    """Cold-interpreter import time for one module."""
    code = (
        "import time;t=time.perf_counter();"
        f"import {module};"
        "print('%.4f' % (time.perf_counter()-t))"
    )
    out = subprocess.run([_python(), "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip().splitlines()[-1])


def _time_mining() -> float:
    """Wall clock of the fixed end-to-end mining scenario."""
    out = subprocess.run(
        [_python(), "scripts/bench_mining_e2e.py", *MINING_ARGS],
        cwd=str(ROOT), capture_output=True, text=True, check=True)
    match = re.search(r"wall clock\s*:\s*([0-9.]+)", out.stdout)
    if not match:
        raise RuntimeError(f"could not parse bench output:\n{out.stdout}")
    return float(match.group(1))


def _profile() -> dict:
    sys.path.insert(0, str(ROOT))
    from quant.common.runtime_profile import runtime_profile

    return runtime_profile().as_dict()


def _calibration() -> float:
    """Fixed CPU-bound probe, to tell "slow code" from "busy machine".

    Spread alone cannot catch a uniformly slower box - every sample is
    inflated together.  Comparing this against the value stored with the
    baseline can (observed 4x inflation at 94% CPU load).
    """
    start = time.perf_counter()
    total = 0.0
    for i in range(120_000):
        total += (i % 97) ** 0.5
    # `total` is only here to keep the loop honest; the elapsed time is the
    # measurement.
    assert total >= 0.0
    return time.perf_counter() - start


def _measure(fn, repeat: int) -> tuple[float, float]:
    """Return (best, worst) over ``repeat`` runs.

    The best run is the right estimator on a shared box: other work can only
    make a run slower, never faster.
    """
    samples = [fn() for _ in range(repeat)]
    return min(samples), max(samples)


def measure(repeat: int) -> tuple[dict[str, float], dict[str, float]]:
    results: dict[str, float] = {}
    spread: dict[str, float] = {}

    best, worst = _measure(_calibration, repeat)
    results["calibration"] = round(best, 4)
    spread["calibration"] = round(worst / max(best, 1e-9), 2)

    best, worst = _measure(_time_mining, repeat)
    results["mining_e2e"] = round(best, 3)
    spread["mining_e2e"] = round(worst / max(best, 1e-9), 2)

    for module in IMPORT_TARGETS:
        key = "import_" + module.replace(".", "_")
        best, worst = _measure(lambda m=module: _time_import(m), repeat)
        results[key] = round(best, 3)
        spread[key] = round(worst / max(best, 1e-9), 2)
    return results, spread


def _print_header(profile, results, spread) -> None:
    print("=" * 60)
    print("bench_all")
    print("=" * 60)
    print(f"profile : {profile}")
    for key, value in results.items():
        print(f"{key:<52} {value:>8.3f} s   (worst/best {spread[key]:.2f}x)")


def _load_status(previous, results, spread):
    """``(busy, stored_calibration, noisy_keys)`` for this run."""
    stored_calibration = (previous.get("results") or {}).get("calibration")
    busy = bool(stored_calibration) and \
        results["calibration"] > stored_calibration * 1.5
    noisy = sorted(k for k, ratio in spread.items() if ratio >= 1.5)
    return busy, stored_calibration, noisy


def _print_load_warnings(busy, stored_calibration, results, spread, noisy) -> None:
    if busy:
        print()
        print(f"WARNING: the box is busy - the calibration probe took "
              f"{results['calibration']:.3f}s vs {stored_calibration:.3f}s "
              f"stored with the baseline ({results['calibration']/stored_calibration:.1f}x).")
        print("         Every metric is inflated together, so the numbers are")
        print("         not comparable; re-run when idle, or pass --force.")
    if noisy:
        print()
        print("WARNING: this box looks busy - "
              + ", ".join(f"{k} spread {spread[k]:.2f}x" for k in noisy))
        print("         best-of-N absorbs some of it, but the baseline is not")
        print("         trustworthy; re-run when idle, or pass --force.")


def _print_comparison(previous, results) -> None:
    print()
    print("vs baseline " + previous.get("measured_at", "?"))
    for key, value in results.items():
        old = (previous.get("results") or {}).get(key)
        if old is None:
            print(f"  {key:<50} (new)")
            continue
        delta = value - old
        flag = "slower" if delta > max(0.05 * old, 0.02) else (
            "faster" if delta < -max(0.05 * old, 0.02) else "same")
        print(f"  {key:<50} {old:7.3f} -> {value:7.3f}  ({flag})")


def _persist_baseline(payload, args, *, block: bool, started: float) -> None:
    if args.no_write:
        print(f"\n--no-write: left {BASELINE.relative_to(ROOT)} untouched")
        return
    if block and not args.force:
        print(f"\nkept the existing {BASELINE.relative_to(ROOT)} - "
              "pass --force to overwrite it anyway")
        return
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {BASELINE.relative_to(ROOT)} "
          f"(best of {args.repeat}; total {time.time()-started:.1f}s)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="write the baseline even if the box looks busy")
    parser.add_argument("--no-write", action="store_true",
                        help="measure only; never touch the baseline file")
    args = parser.parse_args()

    started = time.time()
    profile = _profile()
    results, spread = measure(args.repeat)

    payload = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "profile": profile,
        "repeat": args.repeat,
        "results": results,
        "spread": spread,
    }

    _print_header(profile, results, spread)

    previous = (json.loads(BASELINE.read_text(encoding="utf-8"))
                if BASELINE.exists() else {})
    busy, stored_calibration, noisy = _load_status(previous, results, spread)
    _print_load_warnings(busy, stored_calibration, results, spread, noisy)

    if args.compare:
        if previous:
            _print_comparison(previous, results)
        else:
            print(f"\nno baseline at {BASELINE}")

    _persist_baseline(payload, args, block=bool(noisy or busy), started=started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
