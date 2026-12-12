"""每日快照调度器。

执行流程：
  1. 判断今日是否为交易日（不是则跳过）
  2. 调用 home/update_sectors.py 拉取当日板块资金流
  3. 调用 home/merge_daily.py --apply 将当日数据增量合并进主 CSV（P0-2 改接）
  4. 调用 home/backfill_history.py --kline-only 刷新 THS 板块 K 线缓存（非阻断）
  5. 调用 SnapshotManager.create() 创建 SNAP-YYYYMMDD-001
  6. 同步自选股日K；ETF/资金日更（etf_daily_jobs，含 capital_flow_etf）
  7. 记录执行日志到 logs/snapshot/snapshot.log

用法：
  # 手动执行
  python -m home.snapshot_worker.daily_scheduler

  # 强制执行（即使非交易日）
  python -m home.snapshot_worker.daily_scheduler --force

  # Windows 任务计划程序 → scripts/run_snapshot.bat
  # Linux/macOS crontab → scripts/install_snapshot_cron.sh
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.data.snapshot import SnapshotManager  # noqa: E402

from .calendar import (  # noqa: E402
    is_trading_day,
    previous_trading_day,
    snapshot_id_for,
    today_str,
)
from .config import (  # noqa: E402
    LOGS_DIR,
    ROOT,
    SCHEDULE_TIME,
    SECTORS_DIR,
    SNAPSHOTS_DIR,
    TIMEOUT_KLINES,
    TIMEOUT_MERGE,
    TIMEOUT_SECTORS,
)
from .data_lifecycle import RetentionPolicy, apply_retention  # noqa: E402
from .data_preparer import count_records, prepare_source_dir  # noqa: E402
from .kline_sync import sync_daily_klines  # noqa: E402

# 自选股清单（deploy/app_server.py PORTF_P 约定：{"holdings": [{"code": ...}], "cash": ...}）
# 任务规格定位于 deploy/data/，实际服务写 deploy/，两处都做防御式探测
PORTFOLIO_CANDIDATES = (
    ROOT / "deploy" / "data" / "portfolio.json",
    ROOT / "deploy" / "portfolio.json",
)

# ── 日志配置 ─────────────────────────────────────────────────────────────────
LOG_DIR = Path(LOGS_DIR)
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"snapshot_{datetime.now():%Y%m}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [snapshot] %(levelname)-8s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
# 强制 stdout UTF-8（Windows GBK 默认无法处理 emoji）
with contextlib.suppress(AttributeError, OSError):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
log = logging.getLogger(__name__)


# ── 主调度函数 ────────────────────────────────────────────────────────────────

def _degraded_layers_from_status() -> list[str]:
    """读取 update_sectors 落盘的 status.json，返回降级层次列表。"""
    path = ROOT / "home" / "data" / "sectors" / "status.json"
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return []
    degraded = data.get("degraded")
    return list(degraded) if isinstance(degraded, list) else []


def step1_fetch_sectors() -> bool:
    """步骤 1：拉取当日板块资金流（东方财富）。

    L1/L2（行业/概念行情）失败 → 中止；仅 L3（热门概念个股明细）降级 →
    显式报错但继续，避免个股明细缺失连累整个快照链路。
    """
    log.info("[Step 1/4] 拉取当日板块资金流…")
    t0 = time.time()
    script = ROOT / "home" / "update_sectors.py"
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True, text=True, timeout=TIMEOUT_SECTORS,
            encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        log.exception("update_sectors.py 超时（>%ds）", TIMEOUT_SECTORS)
        return False
    if result.returncode != 0:
        degraded = _degraded_layers_from_status()
        if degraded == ["L3"]:
            log.error(
                "update_sectors.py 判定失败：仅 L3 降级（概念个股明细缺失），"
                "L1/L2 正常；继续合并，但当日数据不完整"
            )
            return True
        log.error(
            "update_sectors.py 退出码 %d，降级层=%s：%s",
            result.returncode,
            degraded or "未知",
            result.stderr[-500:],
        )
        return False
    log.info("  ✓ 完成（耗时 %.1fs）", time.time() - t0)
    return True


def step2_merge_daily() -> bool:
    """步骤 2：增量合并当日板块数据进主 CSV（P0-2 改接 merge_daily）。

    旧版直调 backfill_history.py --days 5 属已拆地雷：该脚本旧版无 argparse，
    参数被静默忽略并触发全量重建覆盖主 CSV。
    """
    log.info("[Step 2/4] 增量合并当日板块数据（merge_daily --apply）…")
    t0 = time.time()
    script = ROOT / "home" / "merge_daily.py"
    try:
        result = subprocess.run(
            [sys.executable, str(script), "--apply"],
            capture_output=True, text=True, timeout=TIMEOUT_MERGE,
            encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        log.exception("merge_daily.py 超时（>%ds）", TIMEOUT_MERGE)
        return False
    if result.returncode != 0:
        log.error(
            "merge_daily.py 退出码 %d：%s",
            result.returncode,
            (result.stderr or result.stdout)[-500:],
        )
        return False
    log.info("  ✓ 完成（耗时 %.1fs）", time.time() - t0)
    return True


def step2b_refresh_kline_cache() -> bool:
    """步骤 2b：刷新 THS 板块 K 线缓存（--kline-only，非阻断）。

    缓存消费方：deploy/hotspot_analyzer.py、quant/sector/n_pattern_analyzer.py。
    失败仅告警不中止（快照链路不依赖此缓存）。
    """
    log.info("[Step 2b/4] 刷新板块 K 线缓存（backfill_history --kline-only）…")
    t0 = time.time()
    script = ROOT / "home" / "backfill_history.py"
    try:
        result = subprocess.run(
            [sys.executable, str(script), "--kline-only"],
            capture_output=True, text=True, timeout=TIMEOUT_KLINES,
            encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        log.exception("backfill_history.py --kline-only 超时（>%ds）", TIMEOUT_KLINES)
        return False
    if result.returncode != 0:
        log.error(
            "backfill_history.py --kline-only 退出码 %d：%s",
            result.returncode,
            (result.stderr or result.stdout)[-500:],
        )
        return False
    log.info("  ✓ 完成（耗时 %.1fs）", time.time() - t0)
    return True


def step2c_apply_data_lifecycle() -> bool:
    """Apply bounded retention after the merge has committed the daily data."""
    log.info("[Step 2c/5] 清理过期板块数据产物…")
    try:
        report = apply_retention(SECTORS_DIR, policy=RetentionPolicy())
    except Exception:  # noqa: BLE001 — lifecycle cleanup is non-critical
        log.exception("数据生命周期清理失败")
        return False
    log.info("  ✓ 清理 %d 个过期文件；保留 downloads=%d daily=%d backups=%d caches=%d",
                len(report.deleted), report.retained["daily_downloads"],
                report.retained["daily_archives"], report.retained["main_backups"],
                report.retained["cache_files"])
    return True


def step3_create_snapshot(trade_date: str) -> Path | None:
    """步骤 3：创建 Snapshot。

    Returns:
        成功 → 快照目录路径；失败 → None
    """
    log.info("[Step 3/4] 创建 Snapshot…")
    try:
        snap_id = snapshot_id_for(datetime.strptime(trade_date, "%Y-%m-%d"))
    except (ValueError, TypeError):
        log.exception("非法的 trade_date=%r", trade_date)
        return None
    snap_root = SNAPSHOTS_DIR

    # 幂等检查
    target_dir = snap_root / snap_id
    if target_dir.exists():
        log.warning("快照 %s 已存在，跳过（幂等）", snap_id)
        return target_dir

    mgr = SnapshotManager(root=snap_root)

    # 准备源数据（临时目录）
    with tempfile.TemporaryDirectory(prefix="snap_src_") as tmp:
        work_dir = Path(tmp) / snap_id
        try:
            source_dir = prepare_source_dir(trade_date, work_dir)
        except (FileNotFoundError, OSError, PermissionError):
            log.exception("准备源数据失败")
            return None

        record_count = count_records(source_dir)
        log.info("  源数据：%d 条记录", record_count)

        try:
            snap = mgr.create(
                snapshot_id=snap_id,
                source_dir=source_dir,
                dataset_name="板块资金流快照",
                dataset_version=trade_date.replace("-", ""),
                source="eastmoney",
                effective_start=trade_date,
                effective_end=trade_date,
                record_count=record_count,
            )
        except Exception:
            log.exception("SnapshotManager.create 失败")
            return None

    log.info("  ✓ 创建成功：%s（checksum=%s）", snap.snapshot_id, snap.checksum[:12])
    return target_dir


def step4_register_universe(snapshot_dir: Path) -> bool:
    """步骤 4：在 UniverseStore 中注册快照元数据（sidecar JSON）。"""
    log.info("[Step 4/4] 注册快照到 Universe…")
    sidecar = snapshot_dir / "universe_binding.json"
    try:
        binding = {
            "snapshot_id": snapshot_dir.name,
            "binding_time": datetime.now().isoformat(),
            "module": "snapshot_worker.daily_scheduler.step4",
        }
        with sidecar.open("w", encoding="utf-8") as f:
            json.dump(binding, f, ensure_ascii=False, indent=2)
    except Exception:
        log.exception("注册 Universe 失败")
        return False
    log.info("  ✓ Universe 绑定信息已写入 %s", sidecar.name)
    return True


def _load_portfolio_codes() -> list[str]:
    """读取自选股清单（防御式解析，文件缺失/结构异常均返回空列表并降级）。

    兼容结构：
      - {"holdings": [{"code": "sh600519", ...}], "cash": ...}（app_server 约定）
      - {"codes": ["sh600519", ...]}
      - 顶层即为列表 ["sh600519", ...] / [{"code": ...}, ...]
    """
    path = next((p for p in PORTFOLIO_CANDIDATES if p.exists()), None)
    if path is None:
        log.warning("自选股清单不存在（已探测 %s），step5 跳过",
                    ", ".join(str(p) for p in PORTFOLIO_CANDIDATES))
        return []
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        log.exception("读取自选股清单失败")
        return []

    items = data
    if isinstance(data, dict):
        items = data.get("holdings") or data.get("codes") or []
    if not isinstance(items, list):
        log.error("自选股清单结构无法识别（%s），step5 跳过", path)
        return []

    codes = []
    for item in items:
        code = item.get("code") if isinstance(item, dict) else item
        if isinstance(code, str) and code.strip():
            codes.append(code.strip())
    return codes


def step5_sync_klines() -> dict:
    """步骤 5：同步自选股个股日K快照（KL-{code}-{YYYYMMDD}）。

    异常隔离：本步骤失败不阻断调度整体（遵循 step4 惯例，记录日志并返回）。
    """
    log.info("[Step 5/6] 同步自选股个股日K快照…")
    t0 = time.time()
    codes = _load_portfolio_codes()
    if not codes:
        log.warning("  自选股清单为空，step5 跳过")
        return {"ok": [], "skip": [], "fail": []}

    # 计算最近交易日（今日非交易日则回退到上一个交易日）
    trade_date = previous_trading_day(datetime.now()).strftime("%Y-%m-%d")
    log.info("  目标交易日 %s，共 %d 只标的", trade_date, len(codes))

    try:
        mgr = SnapshotManager(root=SNAPSHOTS_DIR)
        result = sync_daily_klines(codes, trade_date, mgr)
    except Exception:  # noqa: BLE001 — 步骤级兜底，不影响调度结论
        log.exception("  step5 执行异常")
        return {"ok": [], "skip": [], "fail": list(codes)}

    log.info("  ✓ 完成（耗时 %.1fs，ok=%d skip=%d fail=%d）",
             time.time() - t0, len(result["ok"]),
             len(result["skip"]), len(result["fail"]))
    return result


def step6_persist_etf_daily(trade_date: str) -> dict:
    """步骤 6：ETF/资金日更落盘（非阻断；深市份额靠日存累积）。

    跑 ``etf_daily_jobs`` 注册表（内置 capital_flow_etf）。可用
    ``VIBE_ETF_DAILY=0`` 关闭。
    """
    if os.getenv("VIBE_ETF_DAILY", "1") == "0":
        log.info("[Step 6/6] ETF 日更已禁用（VIBE_ETF_DAILY=0），跳过")
        return {"ok": True, "skipped": True, "reason": "disabled"}
    log.info("[Step 6/6] ETF/资金日更落盘…")
    t0 = time.time()
    try:
        from quant.analysis.etf_daily_jobs import run_jobs

        out = run_jobs(
            None,
            asof=trade_date,
            force=False,
            fetch_nav=True,
            rebuild_snapshot=True,
            sleep_s=0.2,
        )
    except Exception:  # noqa: BLE001 — 步骤级兜底
        log.exception("  step6 ETF 日更异常")
        return {"ok": False, "error": "step6_exception"}
    log.info(
        "  ✓ ETF 日更完成（耗时 %.1fs，ok=%s errors=%s）",
        time.time() - t0,
        out.get("ok"),
        out.get("errors") or [],
    )
    return out if isinstance(out, dict) else {"ok": False}


def run(force: bool = False, dry_run: bool = False) -> int:
    """主入口。

    Args:
        force: True → 强制执行（即使非交易日，用于测试）
        dry_run: True → 仅打印步骤不执行（环境变量 SNAPSHOT_DRY_RUN=1 也会触发）

    Returns:
        退出码（0=成功，1=失败）
    """
    # ENV 覆盖（运维友好）
    if os.getenv("SNAPSHOT_DRY_RUN", "0") == "1":
        dry_run = True
    if os.getenv("SNAPSHOT_FORCE", "0") == "1":
        force = True

    log.info("=" * 60)
    log.info("Snapshot 调度开始 [date=%s, force=%s, dry_run=%s, time=%s]",
             today_str(), force, dry_run, SCHEDULE_TIME)

    if not force and not is_trading_day():
        log.info("今日非交易日，跳过")
        return 0

    trade_date = today_str()

    if dry_run:
        log.info("[DRY-RUN] 跳过实际执行，仅验证步骤编排")
        log.info("  - Step 1: %s", ROOT / "home" / "update_sectors.py")
        log.info("  - Step 2: %s --apply", ROOT / "home" / "merge_daily.py")
        log.info("  - Step 2b: %s --kline-only", ROOT / "home" / "backfill_history.py")
        log.info("  - Step 2c: 数据生命周期清理（下载 / daily / 备份 / 缓存）")
        log.info("  - Step 3: snapshot_id=%s, dir=%s", snapshot_id_for(datetime.strptime(trade_date, "%Y-%m-%d")), SNAPSHOTS_DIR)
        log.info("  - Step 4: universe_binding.json")
        log.info("  - Step 5: 自选股日K快照（KL-<code>-<YYYYMMDD>）")
        log.info("  - Step 6: ETF/资金日更（etf_daily_jobs，含 capital_flow_etf）")
        log.info("[OK] Dry-run 完成")
        return 0

    # 依次执行各步骤；step1/2/3 失败立即返回，step2b 非阻断
    if not step1_fetch_sectors():
        log.error("Step 1 失败，中止")
        return 1
    if not step2_merge_daily():
        log.error("Step 2 失败，中止")
        return 1
    if not step2b_refresh_kline_cache():
        log.warning("Step 2b K 线缓存刷新失败，不阻断快照流程")
    snap_dir = step3_create_snapshot(trade_date)
    if not step2c_apply_data_lifecycle():
        log.warning("Step 2c 数据生命周期清理失败，不阻断快照流程")
    if snap_dir is None:
        log.error("Step 3 失败，中止")
        return 1
    step4_register_universe(snap_dir)

    kline_result = step5_sync_klines()
    log.info("调度报告：step5 个股日K ok=%d skip=%d fail=%d",
             len(kline_result["ok"]), len(kline_result["skip"]),
             len(kline_result["fail"]))

    etf_result = step6_persist_etf_daily(trade_date)
    log.info(
        "调度报告：step6 ETF日更 ok=%s skipped=%s",
        etf_result.get("ok"),
        etf_result.get("skipped"),
    )

    log.info("[OK] Snapshot 调度完成：%s", snap_dir.name)
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="每日快照调度器")
    parser.add_argument("--force", action="store_true",
                        help="强制执行（即使非交易日）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅验证步骤编排，不实际执行")
    args = parser.parse_args()
    sys.exit(run(force=args.force, dry_run=args.dry_run))
