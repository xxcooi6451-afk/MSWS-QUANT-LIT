"""run_service.py：BacktestRun 生命周期服务。

职责：
  - submit_run：提交回测 → 入库 + 落 sidecar payload
  - reproduce：读取参数 + snapshot 重跑 → 比对中间状态
  - evaluate_run：Integrity Gate 评估（P0-05）

IFC-R3 §8 + ACC §8：Gate 三态 PASS / FAIL / UNKNOWN。
UNKNOWN 触发源：
  - snapshot_id = UNKNOWN（数据血缘不明）
  - universe_version = UNKNOWN（成分版本不明）
  - universe_id / snapshot_id 均为空（基础元数据缺失）
"""
import threading

from .engine_v2 import run_next_open
from .integrity import IntegrityGate, LookAheadDetector
from .policies import CostPolicy, ExecutionPolicy
from .store.run_store import RunStore, load_payload, save_payload

TOL = 1e-6

# ── 内部辅助 ─────────────────────────────────────────────────────────────────

_signals_lock = threading.Lock()
signals_fn = None


def bind_signals(fn):
    with _signals_lock:
        global signals_fn
        signals_fn = fn


def _fresh_equity(scenario, bars, closes, signals_impl=None):
    params = scenario.get("params") or {}
    s_type = scenario.get("strategy_type") or "ma_cross"
    if (s_type in ("ma", "ma_cross") and signals_impl is not None
            and "short" in params and "long" in params):
        # 兼容路径：ma/ma_cross 且参数齐全时沿用旧信号源（golden/pipeline 语义不变）
        signals = signals_impl(closes, params["short"], params["long"])
    else:
        # 通用路径（M2）：任意策略类型经统一信号生成器
        from .backtest.strategy import generate_signals
        signals = generate_signals(bars, s_type, params)
    nav, trades = run_next_open(
        bars, signals,
        CostPolicy(fee_rate=scenario["fee_rate"], slippage_rate=scenario["slippage_rate"]),
        ExecutionPolicy(timing=scenario.get("execution_timing", "next_open"),
                        delay_bars=scenario.get("delay_bars", 1),
                        max_wait_bars=scenario.get("max_wait_bars", 10)),
        scenario["cash"])
    return signals, nav, trades


def _diff_trades_then_nav(golden, fresh, errs):
    gt, nt = golden["trades"], fresh["trades"]
    if len(gt) != len(nt):
        errs.append(f"trades count: {len(gt)} vs {len(nt)}")
        return
    for i, (a, b) in enumerate(zip(gt, nt, strict=False)):
        for k in ("date", "side", "shares", "signal_time", "submitted_time", "fill_time"):
            if a[k] != b[k]:
                errs.append(f"trade[{i}].{k}: {a[k]!r} vs {b[k]!r}")
        for k in ("price", "fee"):
            if abs(a[k] - b[k]) > TOL:
                errs.append(f"trade[{i}].{k}: {a[k]!r} vs {b[k]!r}")
    ge, ne = golden["equity_curve"], fresh["equity_curve"]
    if len(ge) != len(ne):
        errs.append(f"equity length: {len(ge)} vs {len(ne)}")
        return
    for i, (a, b) in enumerate(zip(ge, ne, strict=False)):
        if a["date"] != b["date"] or abs(a["value"] - b["value"]) > TOL:
            errs.append(f"equity[{i}]: {a!r} vs {b!r}")
            return


# ── 公开 API ──────────────────────────────────────────────────────────────────

def submit_run(store: RunStore, scenario, bars, meta, signals_impl):
    """提交一次新回测：执行 → 入库 → 落 sidecar payload。"""
    bind_signals(signals_impl)
    closes = [b["close"] for b in bars]
    signals, nav, trades = _fresh_equity(scenario, bars, closes, signals_impl)
    payload = {
        "scenario": scenario,
        "dataset_sha256": meta["dataset_sha256"],
        "signals": signals,
        "trades": trades,
        "equity_curve": nav,
    }
    # Plan 3.5 F3: keep the effective trading rules with the run so the report
    # can disclose them and two runs are comparable by rules hash.
    if meta.get("trading_rules") is not None:
        payload["trading_rules"] = meta["trading_rules"]
        payload["trading_rules_hash"] = meta.get("trading_rules_hash", "")
    if meta.get("data_provenance") is not None:
        payload["data_provenance"] = meta["data_provenance"]
        payload["data_provenance_hash"] = meta.get("data_provenance_hash", "")
    run_id = store.insert_run({
        "strategy_id": meta.get("strategy_id", "ma_cross"),
        "strategy_version": meta.get("strategy_version", "1.0.0"),
        "snapshot_id": meta.get("snapshot_id"),
        "universe_id": meta.get("universe_id"),          # 新增 lineage 字段
        "universe_version": meta.get("universe_version", "UNKNOWN"),
        "parameter_hash": meta.get("parameter_hash"),
        "config_hash": meta.get("config_hash", ""),
        "environment_hash": meta.get("environment_hash", ""),
        "code_commit": meta.get("code_commit", "UNKNOWN"),
        "engine_version": "next_open",
        "execution_timing": scenario.get("execution_timing", "next_open"),
        "random_seed": scenario.get("random_seed"),   # 未设 = NULL，兜底 0 会让 Gate 软项 seed_fixed 失效
        "start_date": bars[0]["date"] if bars else None,
        "end_date": bars[-1]["date"] if bars else None,
        "status": "COMPLETED",
        "integrity_status": "PENDING",
    })
    save_payload(store.db_path, run_id, payload)
    return run_id


def reproduce(store: RunStore, run_id, scenario, bars):
    """复现：重跑 + 比对中间状态，失败则标 NOT_REPRODUCIBLE。"""
    payload = load_payload(store.db_path, run_id)
    closes = [b["close"] for b in bars]
    with _signals_lock:
        sf = signals_fn
    signals, nav, trades = _fresh_equity(scenario, bars, closes, sf)
    errs = []
    if payload["signals"] != signals:
        errs.append("signals mismatch")
    _diff_trades_then_nav(payload, {"trades": trades, "equity_curve": nav}, errs)
    if errs:
        store.update_integrity(run_id, "NOT_REPRODUCIBLE", 0.0,
                               status="COMPLETED",
                               reasons=["复跑与首次记录不一致"])
    return errs


def _gate_soft_from_run(run):
    """从 run 记录构建软分项字典。"""
    return {
        "snapshot_completeness": bool(run.get("snapshot_id")
                                      and run.get("snapshot_id") != "UNKNOWN"),
        "universe_version_present": bool(run.get("universe_version")
                                         and run.get("universe_version") != "UNKNOWN"),
        "execution_timing_declared": bool(run.get("execution_timing")),
        "seed_fixed": run.get("random_seed") is not None,
    }


def _gate_unknown_from_run(run):
    """从 run 记录推导 UNKNOWN 触发源（证据缺失 → 转人工）。"""
    reasons = []
    if not run.get("snapshot_id") or run.get("snapshot_id") == "UNKNOWN":
        reasons.append("snapshot_id 为 UNKNOWN，数据血缘无法确认")
    if not run.get("universe_version") or run.get("universe_version") == "UNKNOWN":
        reasons.append("universe_version 为 UNKNOWN，成分版本无法确认")
    if not run.get("universe_id"):
        reasons.append("universe_id 为空，成分来源无法确认")
    return reasons


def evaluate_run(store: RunStore, run_id):
    """Integrity Gate 评估：三态 PASS / FAIL / UNKNOWN。

    F19 五项硬失败（任一 → FAIL，score=0.0，grade=D/INVALID，不计软分项）：
      - LookAheadViolation（fill_time ≤ signal_time 或 as_of 越界）
      - PITViolation / SurvivorshipViolation / ReproducibilityError /
        SnapshotIntegrityError —— 经 run/payload 的 violations 记录
        {"type": 异常名, "message": ...} 或 checksum 标记注入

    证据缺失（任一 → UNKNOWN，≠ PASS，须转人工）：
      - snapshot_id = UNKNOWN 或空
      - universe_version = UNKNOWN 或空
      - universe_id 为空
    """
    run = store.get_run(run_id)
    payload = load_payload(store.db_path, run_id)
    bar_dates = [p["date"] for p in payload["equity_curve"]]

    # ── LookAhead 检测 ──────────────────────────────────────────────────────
    det = LookAheadDetector()
    det.check_signals_vs_fills(payload["trades"], bar_dates)

    # ── 构建 Gate ──────────────────────────────────────────────────────────
    gate = IntegrityGate()

    # 硬失败 1/5：ReproducibilityError（reproduce 已标 NOT_REPRODUCIBLE）
    if run["integrity_status"] == "NOT_REPRODUCIBLE":
        gate.hard_fail(IntegrityGate.REPRODUCIBILITY,
                        "复跑与首次记录不一致（ReproducibilityError）")

    # 硬失败 2/5：LookAheadViolation（实时检测）
    for v in det.violations:
        gate.hard_fail(IntegrityGate.LOOKAHEAD, v)

    # 硬失败 3-5/5：PIT / Survivorship / SnapshotIntegrity —— violations 记录
    for src in (run, payload):
        for v in (src or {}).get("violations") or []:
            if isinstance(v, dict):
                cat = IntegrityGate.category_of(str(v.get("type", "")))
                msg = v.get("message") or v.get("type", "")
            else:
                cat = IntegrityGate.category_of(str(v))
                msg = str(v)
            if cat is None:
                gate.mark_unknown(f"未识别的违规类型，无法归类: {msg}")
            else:
                gate.hard_fail(cat, str(msg))

    # 硬失败（SnapshotIntegrityError）：checksum 明确校验失败
    if payload.get("snapshot_checksum_ok") is False:
        gate.hard_fail(IntegrityGate.SNAPSHOT,
                        "snapshot checksum 校验失败（SnapshotIntegrityError）")

    # UNKNOWN 触发源（证据缺失，≠ PASS，须转人工）
    for reason in _gate_unknown_from_run(run):
        gate.mark_unknown(reason)

    # 软分项计分
    result = gate.gate(_gate_soft_from_run(run), "P0 Integrity Gate 评估")
    store.update_integrity(run_id, result["integrity_status"],
                           result["score"],
                           reasons=result.get("reasons"))
    return result
