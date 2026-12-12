#!/usr/bin/env python3
"""
Golden Harness (V2.1-ACC)

用法:
  python tests/golden/run_golden.py generate
  python tests/golden/run_golden.py verify

- 每个场景显式绑定冻结数据集，并产出 legacy + next_open 双基线。
- legacy 基线为 REFERENCE_ONLY；next_open 为 CORRECTNESS_BASELINE。
- 数据语义写入 dataset_manifest.json，全局血缘写入 golden_manifest.json。
"""

import csv
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "deploy"))
sys.path.insert(0, ROOT)

import core  # noqa: E402

from quant.backtest.corporate_actions import PriceLimitPolicy  # noqa: E402
from quant.backtest.hashes import parameter_hash  # noqa: E402
from quant.engine_v2 import run_next_open  # noqa: E402
from quant.policies import CostPolicy, ExecutionPolicy  # noqa: E402

DATASET_MANIFEST = os.path.join(HERE, "dataset", "dataset_manifest.json")
GOLDEN_MANIFEST = os.path.join(HERE, "golden_manifest.json")
TOL = 1e-6

DATASETS = {
    "sh600519_2018": {
        "file": "sh600519_2018.csv",
        "symbol": "sh600519",
        "range": ["2018-01-01", "2018-12-31"],
        "provider": "tencent",
        "provider_version": "web.ifzq.gtimg.cn fqkline @2026-09-08",
        "price_type": "qfq",
        "price_type_semantics": "前复权",
    },
    "sh600519_2022_2023": {
        "file": "sh600519_2022_2023.csv",
        "symbol": "sh600519",
        "range": ["2022-01-01", "2023-12-31"],
        "provider": "tencent",
        "provider_version": "web.ifzq.gtimg.cn fqkline @2026-09-29",
        "price_type": "qfq",
        "price_type_semantics": "前复权",
    },
    "sz000001_2022_2023": {
        "file": "sz000001_2022_2023.csv",
        "symbol": "sz000001",
        "range": ["2022-01-01", "2023-12-31"],
        "provider": "tencent",
        "provider_version": "web.ifzq.gtimg.cn fqkline @2026-09-29",
        "price_type": "qfq",
        "price_type_semantics": "前复权",
    },
    "bj833171_2021": {
        "file": "bj833171_2021.csv",
        "symbol": "bj833171",
        "range": ["2021-01-01", "2021-12-31"],
        "provider": "tencent",
        "provider_version": "proxy.finance.qq.com newfqkline @2026-09-29",
        "price_type": "raw",
        "price_type_semantics": "未复权",
    },
    "price_limit_synthetic_2026": {
        "file": "price_limit_synthetic_2026.csv",
        "symbol": "synthetic",
        "range": ["2026-09-01", "2026-09-05"],
        "provider": "synthetic",
        "provider_version": "round11-price-limit-contract-v1",
        "price_type": "raw",
        "price_type_semantics": "未复权",
    },
}
DEFAULT_DATASET_ID = "sh600519_2018"
DATASET = os.path.join(HERE, "dataset", DATASETS[DEFAULT_DATASET_ID]["file"])


def _base_scenario(strategy_type, params):
    return {
        "strategy_type": strategy_type,
        "params": params,
        "cash": 100000.0,
        "fee_rate": 0.0003,
        "slippage_rate": 0.001,
    }


SCENARIO = _base_scenario("ma", {"short": 20, "long": 60})
KDJ_SCENARIO = _base_scenario("kdj", {"n": 9, "m1": 3, "m2": 3})
BOLL_SCENARIO = _base_scenario("boll", {"n": 20, "k": 2.0})
BJ_BOLL_SCENARIO = _base_scenario("boll", {"n": 10, "k": 2.0})
PRICE_LIMIT_SCENARIO = _base_scenario("ma", {"short": 1, "long": 2})
PRICE_LIMIT_SCENARIO["price_limit_policy"] = {
    "enabled": True,
    "upper_limit_pct": 0.1,
    "lower_limit_pct": 0.1,
}


def _scenario(
    scenario_id,
    dataset_id,
    manifest_id,
    scenario,
    legacy_name=None,
    next_open_name=None,
):
    return {
        "id": scenario_id,
        "dataset_id": dataset_id,
        "manifest_id": manifest_id,
        "scenario": scenario,
        "legacy_path": os.path.join(
            HERE, "expected", legacy_name or f"legacy_{scenario_id}.json"
        ),
        "next_open_path": os.path.join(
            HERE, "expected", next_open_name or f"next_open_{scenario_id}.json"
        ),
    }


SCENARIOS = [
    _scenario(
        "ma20_60_sh600519_2018",
        "sh600519_2018",
        "GOLDEN-SH600519-2018-MA20-60",
        SCENARIO,
        legacy_name="legacy.json",
        next_open_name="next_open.json",
    ),
    _scenario(
        "kdj_9_3_3_sh600519_2018",
        "sh600519_2018",
        "GOLDEN-SH600519-2018-KDJ-9-3-3",
        KDJ_SCENARIO,
        legacy_name="legacy_kdj.json",
        next_open_name="next_open_kdj.json",
    ),
    _scenario(
        "ma20_60_sh600519_2022_2023",
        "sh600519_2022_2023",
        "GOLDEN-SH600519-2022-2023-MA20-60",
        SCENARIO,
    ),
    _scenario(
        "boll20_sz000001_2022_2023",
        "sz000001_2022_2023",
        "GOLDEN-SZ000001-2022-2023-BOLL20",
        BOLL_SCENARIO,
    ),
    _scenario(
        "boll10_bj833171_2021",
        "bj833171_2021",
        "GOLDEN-BJ833171-2021-BOLL10",
        BJ_BOLL_SCENARIO,
    ),
    _scenario(
        "price_limit_synthetic_2026",
        "price_limit_synthetic_2026",
        "GOLDEN-PRICE-LIMIT-SYNTHETIC-2026",
        PRICE_LIMIT_SCENARIO,
    ),
]


def _entry_for(scenario):
    for entry in SCENARIOS:
        if entry["scenario"] is scenario or entry["scenario"] == scenario:
            return entry
    raise ValueError(f"scenario 未在 SCENARIOS 注册: {scenario!r}")


def _dataset_path(dataset_id):
    return os.path.join(HERE, "dataset", DATASETS[dataset_id]["file"])


def sha256_file(path):
    # 归一化行尾再求哈希：清单里的 sha256 以 LF 计算，而 Windows 检出
    # （core.autocrlf）会把 CSV 落成 CRLF，导致 verify 在 Windows 上误报
    # "dataset sha256 mismatch"。归一化后跨平台一致，Linux 下为无损空操作。
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        digest.update(file.read().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _git_commit():
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return None


def generate_signals(bars, scenario):
    params = scenario["params"]
    if scenario["strategy_type"] == "ma":
        closes = [bar["close"] for bar in bars]
        return core.signals_ma(closes, params["short"], params["long"])
    if scenario["strategy_type"] == "kdj":
        return core.signals_kdj(
            bars, int(params["n"]), int(params["m1"]), int(params["m2"])
        )
    if scenario["strategy_type"] == "boll":
        closes = [bar["close"] for bar in bars]
        return core.signals_boll(closes, params["n"], params["k"])
    raise ValueError(
        "unsupported strategy_type: {!r}".format(scenario["strategy_type"])
    )


def run_legacy(bars, scenario):
    signals = generate_signals(bars, scenario)
    nav, trades = core.run_engine(
        bars, signals, scenario["cash"], scenario["fee_rate"], scenario["slippage_rate"]
    )
    return signals, nav, trades, core.metrics(nav, None)


def run_next_open_baseline(bars, scenario):
    signals = generate_signals(bars, scenario)
    cost = CostPolicy(
        fee_rate=scenario["fee_rate"], slippage_rate=scenario["slippage_rate"]
    )
    execution = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    policy_raw = scenario.get("price_limit_policy")
    policy = PriceLimitPolicy(**policy_raw) if policy_raw else None
    nav, trades = run_next_open(
        bars, signals, cost, execution, scenario["cash"], price_limit_policy=policy
    )
    return signals, nav, trades, core.metrics(nav, None)


def load_bars(dataset_id=DEFAULT_DATASET_ID):
    if dataset_id not in DATASETS:
        raise ValueError(f"dataset_id 未注册: {dataset_id!r}")
    bars = []
    with open(_dataset_path(dataset_id), newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            bars.append(
                {
                    "date": row["date"],
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                }
            )
    return bars


def _payload_meta(entry, scenario, engine_version, validation_status):
    return {
        "golden_id": "{}_{}".format(engine_version, entry["id"]),
        "engine_version": engine_version,
        "execution_semantics": (
            "same_bar_close" if engine_version == "legacy" else "next_open"
        ),
        "validation_status": validation_status,
        "dataset_id": entry["dataset_id"],
        "dataset_sha256": sha256_file(_dataset_path(entry["dataset_id"])),
        "parameter_hash": parameter_hash(scenario),
        "field_sources": {
            "signals": "native_generator",
            "trades": "native_engine",
            "equity_curve": "native_engine",
            "metrics": "native_engine",
        },
        "reconstructed_fields": [],
        "tolerance": {
            "exact": [
                "signals",
                "trade.date",
                "trade.side",
                "trade.shares",
                "trade.signal_time",
                "trade.fill_time",
            ],
            "abs": TOL,
        },
    }


def build_payload(scenario=None):
    if scenario is None:
        scenario = SCENARIO
    entry = _entry_for(scenario)
    bars = load_bars(entry["dataset_id"])
    signals, nav, trades, metrics = run_legacy(bars, scenario)
    return {
        "meta": _payload_meta(entry, scenario, "legacy", "REFERENCE_ONLY"),
        "scenario": scenario,
        "signals": signals,
        "trades": trades,
        "equity_curve": nav,
        "metrics": metrics,
    }


def build_next_open_payload(scenario=None):
    if scenario is None:
        scenario = SCENARIO
    entry = _entry_for(scenario)
    bars = load_bars(entry["dataset_id"])
    signals, nav, trades, metrics = run_next_open_baseline(bars, scenario)
    meta = _payload_meta(entry, scenario, "next_open", "CORRECTNESS_BASELINE")
    meta["timing_invariant"] = "all fills satisfy fill_time > signal_time"
    return {
        "meta": meta,
        "scenario": scenario,
        "signals": signals,
        "trades": trades,
        "equity_curve": nav,
        "metrics": metrics,
    }


def cmd_generate():
    import time

    os.makedirs(os.path.join(HERE, "expected"), exist_ok=True)

    dataset_entries = {}
    for dataset_id, spec in DATASETS.items():
        dataset_entries[dataset_id] = {
            **spec,
            "format": "csv",
            "columns": ["date", "open", "high", "low", "close", "volume"],
            "currency": "CNY",
            "price_unit": "CNY",
            "volume_unit": "shares",
            "bar_count": len(load_bars(dataset_id)),
            "sha256": sha256_file(_dataset_path(dataset_id)),
        }
    with open(DATASET_MANIFEST, "w", encoding="utf-8") as file:
        json.dump({"datasets": dataset_entries}, file, ensure_ascii=False, indent=2)

    golden_files = []
    scenario_entries = []
    for entry in SCENARIOS:
        scenario = entry["scenario"]
        legacy_payload = build_payload(scenario)
        with open(entry["legacy_path"], "w", encoding="utf-8") as file:
            json.dump(legacy_payload, file, ensure_ascii=False, indent=2)

        next_open_payload = build_next_open_payload(scenario)
        with open(entry["next_open_path"], "w", encoding="utf-8") as file:
            json.dump(next_open_payload, file, ensure_ascii=False, indent=2)

        legacy_rel = "expected/{}".format(os.path.basename(entry["legacy_path"]))
        next_open_rel = "expected/{}".format(os.path.basename(entry["next_open_path"]))
        golden_files.extend([legacy_rel, next_open_rel])
        scenario_entries.append(
            {
                "golden_id": entry["manifest_id"],
                "dataset_id": entry["dataset_id"],
                "strategy": {
                    "type": scenario["strategy_type"],
                    "params": scenario["params"],
                },
                "scenario": scenario,
                "parameter_hash": parameter_hash(scenario),
                "golden_files": [legacy_rel, next_open_rel],
            }
        )
        for trade in next_open_payload["trades"]:
            assert trade["fill_time"] > trade["signal_time"], (
                "next_open invariant broken"
            )

    default_dataset = dataset_entries[DEFAULT_DATASET_ID]
    manifest = {
        "golden_id": SCENARIOS[0]["manifest_id"],
        "dataset_id": DEFAULT_DATASET_ID,
        "dataset_file": "dataset/{}".format(default_dataset["file"]),
        "dataset_checksum": default_dataset["sha256"],
        "dataset_sha256": default_dataset["sha256"],
        "datasets": dataset_entries,
        "snapshot_id": None,
        "strategy": {
            "type": SCENARIO["strategy_type"],
            "params": SCENARIO["params"],
        },
        "initial_cash": SCENARIO["cash"],
        "fee": SCENARIO["fee_rate"],
        "slippage": SCENARIO["slippage_rate"],
        "scenario": SCENARIO,
        "parameter_hash": parameter_hash(SCENARIO),
        "python_version": platform.python_version(),
        "engine_version": "dual",
        "code_commit": _git_commit(),
        "execution_semantics": ["same_bar_close", "next_open"],
        "timezone": "Asia/Shanghai",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "golden_files": golden_files,
        "scenarios": scenario_entries,
    }
    with open(GOLDEN_MANIFEST, "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    print(
        "GOLDEN GENERATED: %d datasets, %d scenarios"
        % (len(dataset_entries), len(scenario_entries))
    )


def _close(left, right):
    return abs(left - right) <= TOL


def _compare(golden, fresh, label, time_fields=False):
    errors = []
    if golden["meta"]["dataset_id"] != fresh["meta"]["dataset_id"]:
        errors.append("dataset_id mismatch")
    if golden["meta"]["dataset_sha256"] != fresh["meta"]["dataset_sha256"]:
        errors.append("dataset sha256 mismatch (数据集被改动!)")
    if golden["signals"] != fresh["signals"]:
        errors.append("signals mismatch (要求完全一致)")

    golden_trades, fresh_trades = golden["trades"], fresh["trades"]
    if len(golden_trades) != len(fresh_trades):
        errors.append(
            "trades count mismatch: %d vs %d" % (len(golden_trades), len(fresh_trades))
        )
    else:
        for index, (old, new) in enumerate(
            zip(golden_trades, fresh_trades, strict=False)
        ):
            for key in ("date", "side", "shares"):
                if old[key] != new[key]:
                    errors.append(
                        "trade[%d].%s: %r vs %r" % (index, key, old[key], new[key])
                    )
            for key in ("price", "fee"):
                if not _close(old[key], new[key]):
                    errors.append(
                        "trade[%d].%s: %r vs %r" % (index, key, old[key], new[key])
                    )
            if time_fields:
                for key in ("signal_time", "submitted_time", "fill_time"):
                    if old[key] != new[key]:
                        errors.append(
                            "trade[%d].%s: %r vs %r" % (index, key, old[key], new[key])
                        )
                if not new["fill_time"] > new["signal_time"]:
                    errors.append("trade[%d]: fill_time 未严格晚于 signal_time" % index)

    golden_equity, fresh_equity = golden["equity_curve"], fresh["equity_curve"]
    if len(golden_equity) != len(fresh_equity):
        errors.append("equity_curve length mismatch")
    else:
        for index, (old, new) in enumerate(
            zip(golden_equity, fresh_equity, strict=False)
        ):
            if old["date"] != new["date"] or not _close(old["value"], new["value"]):
                errors.append("equity[%d]: %r vs %r" % (index, old, new))
                break

    for key, value in golden["metrics"].items():
        if not _close(float(value), float(fresh["metrics"][key])):
            errors.append(
                "metrics.{}: {!r} vs {!r}".format(key, value, fresh["metrics"][key])
            )

    return [f"{label}: {error}" for error in errors]


def cmd_verify():
    errors = []
    for entry in SCENARIOS:
        scenario = entry["scenario"]
        tag = "{}/{}".format(entry["dataset_id"], scenario["strategy_type"])
        if not os.path.exists(entry["legacy_path"]):
            errors.append("legacy[{}] 基线缺失: {}".format(tag, entry["legacy_path"]))
        else:
            with open(entry["legacy_path"], encoding="utf-8") as file:
                golden = json.load(file)
            if golden["meta"].get("validation_status") != "REFERENCE_ONLY":
                errors.append(f"legacy[{tag}] 基线 validation_status 错误")
            errors.extend(_compare(golden, build_payload(scenario), f"legacy[{tag}]"))

        if not os.path.exists(entry["next_open_path"]):
            errors.append(
                "next_open[{}] 基线缺失: {}".format(tag, entry["next_open_path"])
            )
        else:
            with open(entry["next_open_path"], encoding="utf-8") as file:
                golden = json.load(file)
            if golden["meta"].get("validation_status") != "CORRECTNESS_BASELINE":
                errors.append(f"next_open[{tag}] 基线 validation_status 错误")
            errors.extend(
                _compare(
                    golden,
                    build_next_open_payload(scenario),
                    f"next_open[{tag}]",
                    time_fields=True,
                )
            )

    if errors:
        print("GOLDEN VERIFY FAILED (%d):" % len(errors))
        for error in errors[:30]:
            print("  -", error)
        sys.exit(1)
    print(
        "GOLDEN VERIFY OK (legacy REFERENCE_ONLY + next_open "
        "CORRECTNESS_BASELINE, %d scenarios)" % len(SCENARIOS)
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "generate":
        cmd_generate()
    elif mode == "verify":
        cmd_verify()
    else:
        print("usage: run_golden.py [generate|verify]")
        sys.exit(2)
