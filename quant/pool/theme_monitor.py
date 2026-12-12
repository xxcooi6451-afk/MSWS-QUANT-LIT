"""题材监控轴：N 型 / 老鸭头（研究投影，NOT_REAL_INTENT）。

宇宙 = 题材日池成员；证据 = 结构 × 量能 × 题材 × 进入价。
干净室实现：不依赖 GPL Pine / 第三方形态库源码。
"""
from __future__ import annotations

import logging
import time
from typing import Any

from quant.pool.store import PoolStore, normalize_codes

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = "theme_monitor_n_duck_v1"
RULE_VERSION = "n_duck_v1"
# 数据域：与题材投影(theme_lane)隔离，禁止写回题材子池
DATA_DOMAIN = "n_pattern"

POOL_ROOT = "theme_root"
POOL_MONITOR = "theme_monitor"
POOL_N_SETUP = "theme_mon_n_setup"
POOL_N_TRIGGER = "theme_mon_n_trigger"
POOL_DUCK_NECK = "theme_mon_duck_neck"
POOL_DUCK_BREAK = "theme_mon_duck_break"
POOL_WEAK = "theme_mon_weak"

MONITOR_POOL_IDS = frozenset({
    POOL_MONITOR, POOL_N_SETUP, POOL_N_TRIGGER,
    POOL_DUCK_NECK, POOL_DUCK_BREAK, POOL_WEAK,
})

# 题材投影字段：监控行禁止扁平混入，只放 theme_ctx
_THEME_FLAT_KEYS = frozenset({
    "lane", "lane_zh", "stock_role", "stock_role_zh",
    "stage_ret", "soft_watch", "lbts", "pct_chg",
})

POOL_ZH = {
    POOL_N_SETUP: "N型形成中",
    POOL_N_TRIGGER: "N型突破触发",
    POOL_DUCK_NECK: "老鸭头颈位",
    POOL_DUCK_BREAK: "老鸭头突破",
    POOL_WEAK: "弱证据观察",
}

# 扫描宇宙优先取这些题材子池
UNIVERSE_POOL_IDS = (
    "theme_life_confirmed",
    "theme_life_waiting",
    "theme_life_watch",
    "theme_role_leader",
    "theme_role_core",
)

DEFAULTS: dict[str, Any] = {
    "lookback": 40,
    "swing_w": 3,
    "leg_min": 0.08,
    "pb_min": 0.03,
    "pb_max": 0.25,
    "near_pct": 0.06,
    "brk_eps": 0.002,
    "neck_range": 0.06,
    "vol_shrink": 0.75,
    "vol_exp": 1.2,
    "vol_brk": 1.0,
    "max_scan": 80,
    # 可选：缠论 S0 仅作证据层，不改主桶分类
    "use_chan": True,
}

# 参数校准候选（研究用，不自动写回 DEFAULTS）
CALIB_GRID: tuple[dict[str, Any], ...] = (
    {"leg_min": 0.06, "near_pct": 0.08, "pb_max": 0.30, "vol_shrink": 0.80},
    {"leg_min": 0.08, "near_pct": 0.06, "pb_max": 0.25, "vol_shrink": 0.75},  # 默认
    {"leg_min": 0.10, "near_pct": 0.05, "pb_max": 0.22, "vol_shrink": 0.70},
    {"leg_min": 0.08, "near_pct": 0.08, "pb_max": 0.28, "vol_shrink": 0.85},
    {"leg_min": 0.12, "near_pct": 0.05, "pb_max": 0.20, "vol_shrink": 0.65},
)


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    else:
        return x if x == x else None


def _ymd(v: Any) -> str:
    s = str(v or "").strip().replace("/", "-")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        d = digits[:8]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return ""


def ensure_monitor_tree(store: PoolStore) -> dict[str, str]:
    """题材根下形态监控轴；已存在则复用。"""

    def _ensure(pool_id: str, name: str, parent_id: str | None, *, tags: list[str], desc: str) -> None:
        if store.get(pool_id):
            return
        store.create(
            kind="theme",
            name=name,
            parent_id=parent_id,
            pool_id=pool_id,
            tags=tags,
            desc=desc,
            members=[],
            backtest_cfg={"note": "theme_monitor_projection", "mode": "equal_weight"},
        )

    if not store.get(POOL_ROOT):
        _ensure(POOL_ROOT, "题材作战", None, tags=["theme", "root"], desc="题材日池根")
    _ensure(
        POOL_MONITOR, "形态监控", POOL_ROOT,
        tags=["theme", "monitor", "n_pattern"],
        desc="N型/老鸭头独立数据域 · 只读题材宇宙 · 不改写题材池",
    )
    for pid, name in POOL_ZH.items():
        _ensure(
            pid, name, POOL_MONITOR,
            tags=["theme", "monitor", "n_pattern", pid.replace("theme_mon_", "")],
            desc=f"{name} · {RULE_VERSION} · data_domain={DATA_DOMAIN}",
        )
    return {
        "monitor": POOL_MONITOR,
        "n_setup": POOL_N_SETUP,
        "n_trigger": POOL_N_TRIGGER,
        "duck_neck": POOL_DUCK_NECK,
        "duck_break": POOL_DUCK_BREAK,
        "weak": POOL_WEAK,
    }


def collect_universe(store: PoolStore, *, max_scan: int | None = None) -> list[str]:
    """题材池成员并集（规范化）。"""
    cap = int(max_scan if max_scan is not None else DEFAULTS["max_scan"])
    out: list[str] = []
    seen: set[str] = set()
    for pid in UNIVERSE_POOL_IDS:
        p = store.get(pid)
        if not p:
            continue
        for c in normalize_codes(p.get("members") or []):
            if c in seen:
                continue
            seen.add(c)
            out.append(c)
            if len(out) >= cap:
                return out
    return out


def _load_bars(code: str, *, home: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
    from quant.data.providers.stockdb_local import read_day_bars_native

    bars = read_day_bars_native(code, start=None, end="N", limit=limit, home=home) or []
    out: list[dict[str, Any]] = []
    for b in bars:
        d = _ymd(b.get("date") or b.get("datetime"))
        c = _f(b.get("close"))
        if not d or c is None or c <= 0:
            continue
        out.append({
            "date": d,
            "open": _f(b.get("open")) or c,
            "high": _f(b.get("high")) or c,
            "low": _f(b.get("low")) or c,
            "close": c,
            "volume": _f(b.get("volume") or b.get("vol")) or 0.0,
            "name": str(b.get("name") or ""),
        })
    out.sort(key=lambda x: x["date"])
    return out


def swing_pivots(closes: list[float], *, w: int = 3) -> list[tuple[int, int, float]]:
    """局部峰谷：(index, type(+1峰/-1谷), price)。平台取右侧极值。"""
    n = len(closes)
    if n < 2 * w + 1:
        return []
    raw: list[tuple[int, int, float]] = []
    for i in range(w, n - w):
        left = closes[i - w: i]
        right = closes[i + 1: i + w + 1]
        x = closes[i]
        if (x >= max(left) and x >= max(right)
                and all(x >= v for v in left) and (not left or x > left[-1] or i == w)):
            # 峰：左侧严格不更高，避免平台连记
            raw.append((i, 1, x))
        if (x <= min(left) and x <= min(right)
                and all(x <= v for v in left) and (not left or x < left[-1] or i == w)):
            raw.append((i, -1, x))
    # 去重相邻同型，保留更极值
    pivots: list[tuple[int, int, float]] = []
    for item in raw:
        if pivots and pivots[-1][1] == item[1]:
            prev = pivots[-1]
            if ((item[1] == 1 and item[2] >= prev[2])
                    or (item[1] == -1 and item[2] <= prev[2])):
                pivots[-1] = item
        else:
            pivots.append(item)
    return pivots


def _mean(xs: list[float]) -> float | None:
    vals = [x for x in xs if x is not None and x == x]
    if not vals:
        return None
    return sum(vals) / len(vals)


def detect_n_duck(
    bars: list[dict[str, Any]],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """对单票日 K 判定 N/老鸭头阶段；无结构返回 None。"""
    c = {**DEFAULTS, **(cfg or {})}
    if len(bars) < int(c["swing_w"]) * 2 + 8:
        return None
    lookback = min(int(c["lookback"]), len(bars))
    window = bars[-lookback:]
    closes = [float(b["close"]) for b in window]
    vols = [float(b.get("volume") or 0.0) for b in window]
    pivots = swing_pivots(closes, w=int(c["swing_w"]))
    # 至少需要峰+回撤谷；启动谷可从 H1 前最低点合成
    if len(pivots) < 2:
        return None

    # 取最近的 谷→峰→谷；若缺启动谷，用 H1 之前最低点兜底
    l0 = h1 = l1 = None
    for i in range(len(pivots) - 1, -1, -1):
        idx, typ, px = pivots[i]
        if typ == -1 and l1 is None:
            l1 = (idx, px)
        elif typ == 1 and l1 is not None and h1 is None and idx < l1[0]:
            h1 = (idx, px)
        elif typ == -1 and h1 is not None and l0 is None and idx < h1[0]:
            l0 = (idx, px)
            break
    if h1 is None or l1 is None:
        return None
    if l0 is None:
        pre = closes[: h1[0] + 1]
        if not pre:
            return None
        j = min(range(len(pre)), key=lambda k: pre[k])
        l0 = (j, pre[j])
        if l0[0] >= h1[0]:
            return None

    leg = (h1[1] - l0[1]) / l0[1] if l0[1] > 0 else 0.0
    if leg < float(c["leg_min"]):
        return None
    if h1[1] <= 0:
        return None
    pullback = (h1[1] - l1[1]) / h1[1]
    if pullback < float(c["pb_min"]) or pullback > float(c["pb_max"]):
        return None
    if l1[1] < l0[1] * 0.98:
        return None

    last = closes[-1]
    last_bar = window[-1]
    near = abs(h1[1] - last) / h1[1]
    broken = last >= h1[1] * (1.0 + float(c["brk_eps"]))

    # 颈带：H1→L1 再到最新（或 L1→end）
    neck_slice = window[h1[0]: max(l1[0] + 1, h1[0] + 1)]
    if len(neck_slice) < 2:
        neck_slice = window[h1[0]:]
    neck_closes = [float(b["close"]) for b in neck_slice]
    neck_hi = max(neck_closes) if neck_closes else h1[1]
    neck_lo = min(neck_closes) if neck_closes else l1[1]
    neck_range = (neck_hi - neck_lo) / neck_hi if neck_hi > 0 else 1.0
    rise_vols = vols[l0[0]: h1[0] + 1] or vols[: h1[0] + 1]
    neck_vols = vols[h1[0]: l1[0] + 1] or vols[h1[0]:]
    rise_avg = _mean(rise_vols) or 0.0
    neck_avg = _mean(neck_vols) or 0.0
    vol_ratio = (neck_avg / rise_avg) if rise_avg > 0 else None
    last_vol = vols[-1]
    brk_vol_ok = rise_avg <= 0 or last_vol >= max(neck_avg, rise_avg) * float(c["vol_brk"])
    neck_shrink = vol_ratio is not None and vol_ratio <= float(c["vol_shrink"])
    duck_neck_geo = neck_range <= float(c["neck_range"]) and neck_shrink
    duck_break = broken and last >= neck_hi * (1.0 + float(c["brk_eps"]))
    if duck_break and neck_avg > 0:
        duck_break = last_vol >= neck_avg * float(c["vol_exp"])

    evidence: list[dict[str, Any]] = [
        {
            "layer": "structure",
            "claim": "谷-峰-谷 N 骨架",
            "support": (
                f"L0={window[l0[0]]['date']}@{l0[1]:.2f} "
                f"H1={window[h1[0]]['date']}@{h1[1]:.2f} "
                f"L1={window[l1[0]]['date']}@{l1[1]:.2f} leg={leg:.1%} pb={pullback:.1%}"
            ),
        },
    ]
    if vol_ratio is not None:
        evidence.append({
            "layer": "volume",
            "claim": "颈带相对升浪缩量" if neck_shrink else "颈带缩量不足",
            "support": f"neck_vol/rise_vol={vol_ratio:.2f}",
        })
    if broken:
        evidence.append({
            "layer": "structure",
            "claim": "收盘突破前高 H1",
            "support": f"close={last:.2f} H1={h1[1]:.2f}",
        })

    pattern = "n_setup"
    stage = "forming"
    conf = 0.45
    weak = False

    if duck_break:
        pattern, stage, conf = "duck_break", "triggered", 0.78
    elif broken and brk_vol_ok:
        pattern, stage, conf = "n_trigger", "triggered", 0.7
    elif broken and not brk_vol_ok:
        pattern, stage, conf, weak = "n_trigger", "triggered", 0.5, True
        evidence.append({
            "layer": "volume",
            "claim": "突破量能偏弱 → 降级",
            "support": f"last_vol={last_vol:.0f}",
        })
    elif duck_neck_geo and near <= float(c["near_pct"]) and last < h1[1]:
        pattern, stage, conf = "duck_neck", "forming", 0.62
    elif near <= float(c["near_pct"]) and last < h1[1]:
        pattern, stage, conf = "n_setup", "forming", 0.55
    else:
        # 有骨架但不靠近突破 → 弱观察
        pattern, stage, conf, weak = "n_setup", "forming", 0.35, True
        evidence.append({
            "layer": "structure",
            "claim": "距前高仍远 / 颈带质量一般",
            "support": f"near={near:.1%} neck_range={neck_range:.1%}",
        })

    # 双标签：老鸭头 ⊆ 广义 N；主桶按置信度，次标签进证据
    alt_patterns: list[str] = []
    if pattern == "duck_break":
        alt_patterns.append("n_trigger")
    elif pattern == "duck_neck":
        alt_patterns.append("n_setup")
    elif pattern == "n_trigger" and duck_neck_geo:
        alt_patterns.append("duck_break" if duck_break else "duck_neck")
    elif pattern == "n_setup" and duck_neck_geo:
        alt_patterns.append("duck_neck")
    if alt_patterns:
        evidence.append({
            "layer": "structure",
            "claim": "双标签（主桶按置信度，次标签仅证据）",
            "support": f"primary={pattern} alt={','.join(alt_patterns)}",
        })

    return {
        "pattern": pattern,
        "stage": stage,
        "confidence": round(conf, 2),
        "weak": weak,
        "alt_patterns": alt_patterns,
        "pivots": {
            "l0_date": window[l0[0]]["date"],
            "l0": round(l0[1], 4),
            "h1_date": window[h1[0]]["date"],
            "h1": round(h1[1], 4),
            "l1_date": window[l1[0]]["date"],
            "l1": round(l1[1], 4),
            "neck_hi": round(neck_hi, 4),
            "neck_lo": round(neck_lo, 4),
            "neck_range": round(neck_range, 4),
        },
        "leg_pct": round(leg * 100, 2),
        "pullback_pct": round(pullback * 100, 2),
        "vol_shrink_ratio": None if vol_ratio is None else round(vol_ratio, 3),
        "last_close": round(last, 4),
        "last_date": last_bar["date"],
        "name": last_bar.get("name") or "",
        "evidence": evidence,
        "rule_version": RULE_VERSION,
        "intent_flag": INTENT_FLAG,
    }


def _pattern_pool(hit: dict[str, Any]) -> str:
    if hit.get("weak"):
        return POOL_WEAK
    return {
        "n_setup": POOL_N_SETUP,
        "n_trigger": POOL_N_TRIGGER,
        "duck_neck": POOL_DUCK_NECK,
        "duck_break": POOL_DUCK_BREAK,
    }.get(str(hit.get("pattern") or ""), POOL_WEAK)


def attach_chan_evidence(
    hit: dict[str, Any],
    bars: list[dict[str, Any]],
) -> dict[str, Any]:
    """可选缠论 S0：只追加证据/软置信微调，不改 pattern 主桶。"""
    if not hit:
        return hit
    try:
        from quant.analysis.chan_structure import analyze_structure

        st = analyze_structure(bars, tf="1d")
    except Exception:
        logger.debug("chan_structure attach failed", exc_info=True)
        return hit
    if not st.get("ok"):
        return hit

    out = dict(hit)
    evidence = list(out.get("evidence") or [])
    evidence.append({
        "layer": "chan",
        "claim": f"缠论S0·stance={st.get('stance')}·pos={st.get('pos')}",
        "support": str(st.get("summary") or st.get("note") or ""),
    })
    # 触发态但价格仍在中枢下方：冲突提示（不自动降级主桶）
    if out.get("stage") == "triggered" and st.get("pos") == "below":
        evidence.append({
            "layer": "chan",
            "claim": "突破标签与中枢下方冲突（研究提示）",
            "support": f"invalidation={st.get('invalidation')}",
        })
    elif out.get("stage") == "triggered" and st.get("pos") == "above":
        try:
            out["confidence"] = round(min(0.95, float(out.get("confidence") or 0) + 0.05), 2)
        except (TypeError, ValueError):
            pass
        evidence.append({
            "layer": "chan",
            "claim": "中枢上方离场向上 · 与突破同向",
            "support": f"invalidation={st.get('invalidation')}",
        })

    out["evidence"] = evidence
    out["chan"] = {
        "stance": st.get("stance"),
        "pos": st.get("pos"),
        "invalidation": st.get("invalidation"),
        "summary": st.get("summary"),
        "rule_version": st.get("rule_version"),
        "counts": st.get("counts"),
    }
    return out


def _score_calib_row(stats: dict[str, Any]) -> float:
    """研究分：命中率落在可解释区间、触发不过度、弱桶不过半。"""
    hr = float(stats.get("hit_rate") or 0)
    n_hits = int(stats.get("n_hits") or 0)
    n_trig = int(stats.get("n_triggered") or 0)
    n_weak = int(stats.get("n_weak") or 0)
    if n_hits <= 0:
        return -1.0
    # 目标命中率约 8%–25%
    band = 1.0 - min(abs(hr - 0.16) / 0.16, 1.0)
    trig_share = n_trig / n_hits
    weak_share = n_weak / n_hits
    return round(band * 2.0 - abs(trig_share - 0.35) - max(0.0, weak_share - 0.45), 4)


def _digest_map(store: PoolStore) -> dict[str, dict[str, Any]]:
    root = store.get(POOL_ROOT) or {}
    resolved = root.get("resolved") or {}
    dig = resolved.get("stock_digest") or {}
    out: dict[str, dict[str, Any]] = {}
    if isinstance(dig, dict):
        for k, v in dig.items():
            if isinstance(v, dict):
                out[str(k)] = v
                digits = "".join(ch for ch in str(k) if ch.isdigit())[-6:]
                if digits:
                    out.setdefault(digits, v)
    return out


def is_monitor_pool_id(pool_id: str | None) -> bool:
    pid = str(pool_id or "")
    return pid in MONITOR_POOL_IDS or pid.startswith("theme_mon_")


def _build_monitor_kpis(
    *,
    counts_raw: dict[str, int],
    rows: list[dict[str, Any]],
    n_universe: int,
    asof: str,
) -> dict[str, Any]:
    """监控轴 KPI：命中率 / 触发数 / 双标签 / 分桶。"""
    confs = [float(r.get("confidence") or 0) for r in rows if isinstance(r, dict)]
    n_hits = len(rows)
    n_triggered = sum(
        1 for r in rows if isinstance(r, dict) and r.get("stage") == "triggered"
    )
    n_dual = sum(
        1 for r in rows if isinstance(r, dict) and (r.get("alt_patterns") or [])
    )
    avg_conf = round(sum(confs) / len(confs), 3) if confs else None
    return {
        "asof": asof,
        "n_universe": int(n_universe),
        "n_hits": n_hits,
        "hit_rate": round(n_hits / n_universe, 3) if n_universe else 0.0,
        "avg_confidence": avg_conf,
        "n_triggered": n_triggered,
        "n_dual": n_dual,
        "n_setup": int(counts_raw.get(POOL_N_SETUP) or 0),
        "n_trigger": int(counts_raw.get(POOL_N_TRIGGER) or 0),
        "duck_neck": int(counts_raw.get(POOL_DUCK_NECK) or 0),
        "duck_break": int(counts_raw.get(POOL_DUCK_BREAK) or 0),
        "weak": int(counts_raw.get(POOL_WEAK) or 0),
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "data_domain": DATA_DOMAIN,
        "intent_flag": INTENT_FLAG,
    }


def _project_bucket(
    store: PoolStore,
    pool_id: str,
    rows: list[dict[str, Any]],
    *,
    asof: str,
) -> None:
    """只写入监控池；拒绝误写题材投影池。"""
    if not is_monitor_pool_id(pool_id):
        raise ValueError(f"refuse write non-monitor pool: {pool_id}")
    members = normalize_codes([r.get("symbol") or r.get("code") for r in rows])
    store.update(pool_id, {"members": members})
    store.set_runtime(
        pool_id,
        resolved={
            "members": members,
            "member_rows": rows,
            "n": len(rows),
            "asof": asof,
            "ts": int(time.time()),
            "intent_flag": INTENT_FLAG,
            "version": VERSION,
            "rule_version": RULE_VERSION,
            "data_domain": DATA_DOMAIN,
            "research_only": True,
            "ranking_integration": "disabled",
            # 明确：本 resolved 不含题材投影语义
            "source_universe": "theme_lanes_readonly",
        },
    )


def sync_theme_monitor(
    store: PoolStore,
    *,
    asof: str | None = None,
    codes: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
    stockdb_home: str | None = None,
    refresh_entry: bool = True,
) -> dict[str, Any]:
    """只读题材宇宙 → 仅投影到监控子池（绝不改写题材投影池数据）。"""
    ensure_monitor_tree(store)
    conf = {**DEFAULTS, **(cfg or {})}
    day = _ymd(asof) or time.strftime("%Y-%m-%d")
    # 只读题材池成员列表，不 update 这些池
    universe = normalize_codes(codes) if codes else collect_universe(store, max_scan=int(conf["max_scan"]))
    digests = _digest_map(store)

    buckets: dict[str, list[dict[str, Any]]] = {pid: [] for pid in POOL_ZH}
    errors: dict[str, str] = {}

    use_chan = bool(conf.get("use_chan", True))
    for code in universe:
        try:
            bars = _load_bars(code, home=stockdb_home, limit=max(60, int(conf["lookback"]) + 20))
            hit = detect_n_duck(bars, cfg=conf)
            if not hit:
                continue
            if use_chan:
                hit = attach_chan_evidence(hit, bars)
            dig = digests.get(code) or digests.get("".join(ch for ch in code if ch.isdigit())[-6:]) or {}
            piv = hit.get("pivots") or {}
            # 形态锚点（几何）≠ 进入监控池日（roster 另记）
            anchor_date = piv.get("l1_date") or hit.get("last_date") or day
            anchor_px = piv.get("l1") or hit.get("last_close")
            last_close = hit.get("last_close")
            since_anchor = None
            if anchor_px and last_close and anchor_px > 0:
                since_anchor = round((last_close / anchor_px - 1.0) * 100.0, 2)
            evidence = list(hit.get("evidence") or [])
            evidence.append({
                "layer": "theme_ctx",
                "claim": "只读题材宇宙引用（非题材池字段）",
                "support": (
                    f"theme={dig.get('theme_name') or '—'} "
                    f"lane={dig.get('lane') or '—'} "
                    f"role={dig.get('stock_role') or '—'}"
                ),
            })
            evidence.append({
                "layer": "price",
                "claim": "形态锚=回撤低点L1；池进入价由监控池 roster 单独日更",
                "support": (
                    f"anchor={anchor_date}@{anchor_px} last={last_close} "
                    f"since_anchor={since_anchor}"
                ),
            })
            row = {
                "code": "".join(ch for ch in code if ch.isdigit())[-6:],
                "symbol": code,
                "name": hit.get("name") or dig.get("name") or "",
                "data_domain": DATA_DOMAIN,
                "pattern": hit["pattern"],
                "stage": hit["stage"],
                "confidence": hit["confidence"],
                "alt_patterns": list(hit.get("alt_patterns") or []),
                "chan": hit.get("chan"),
                "pivots": piv,
                "leg_pct": hit.get("leg_pct"),
                "pullback_pct": hit.get("pullback_pct"),
                "vol_shrink_ratio": hit.get("vol_shrink_ratio"),
                # 形态锚（N/老鸭头几何），勿与题材池 entered_at 混淆
                "pattern_anchor_date": anchor_date,
                "pattern_anchor_price": anchor_px,
                "since_anchor_pct": since_anchor,
                # 进入监控池：日更时由 roster 锁定；此处先占位 asof
                "entered_at": day,
                "entry_date": day,
                "entry_close": last_close,
                "last_close": last_close,
                "since_entry_pct": 0.0 if last_close else None,
                # 题材仅作引用上下文
                "theme_ctx": {
                    "theme_name": dig.get("theme_name") or "",
                    "lane": dig.get("lane"),
                    "lane_zh": dig.get("lane_zh"),
                    "stock_role": dig.get("stock_role"),
                    "stock_role_zh": dig.get("stock_role_zh"),
                },
                "evidence": evidence,
                "intent_flag": INTENT_FLAG,
                "rule_version": RULE_VERSION,
            }
            buckets[_pattern_pool(hit)].append(row)
        except Exception as exc:
            logger.debug("theme_monitor scan failed %s", code, exc_info=True)
            errors[code] = str(exc)

    for pid, rows in buckets.items():
        rows.sort(key=lambda r: (-float(r.get("confidence") or 0), str(r.get("code") or "")))
        _project_bucket(store, pid, rows, asof=day)

    all_rows = [r for rows in buckets.values() for r in rows]
    _project_bucket(store, POOL_MONITOR, all_rows, asof=day)

    if refresh_entry:
        try:
            from quant.pool.member_stats import refresh_pool_member_stats

            for pid in (POOL_MONITOR, *POOL_ZH.keys()):
                p = store.get(pid)
                if p and p.get("members"):
                    refresh_pool_member_stats(
                        store, pid, asof=day, force=True, stockdb_home=stockdb_home,
                    )
        except Exception:
            logger.exception("theme_monitor entry refresh failed")

    # 刷新后以监控根池最终行重算 KPI（含 roster 进入价）
    mon = store.get(POOL_MONITOR) or {}
    final_rows = list(((mon.get("resolved") or {}).get("member_rows") or all_rows))
    counts = {pid: len(rows) for pid, rows in buckets.items()}
    kpis = _build_monitor_kpis(
        counts_raw=counts,
        rows=final_rows,
        n_universe=len(universe),
        asof=day,
    )
    try:
        resolved = dict((mon.get("resolved") or {}))
        resolved["kpis"] = kpis
        resolved["counts_raw"] = counts
        resolved["counts"] = {POOL_ZH[k]: v for k, v in counts.items()}
        store.set_runtime(POOL_MONITOR, resolved=resolved)
    except Exception:
        logger.debug("theme_monitor kpi write failed", exc_info=True)

    return {
        "ok": True,
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "data_domain": DATA_DOMAIN,
        "intent_flag": INTENT_FLAG,
        "asof": day,
        "n_universe": len(universe),
        "n_hits": len(all_rows),
        "counts": {POOL_ZH[k]: v for k, v in counts.items()},
        "counts_raw": counts,
        "kpis": kpis,
        "errors": len(errors),
        "wrote_pools": sorted(MONITOR_POOL_IDS),
        "theme_pools_mutated": False,
        "research_only": True,
        "ranking_integration": "disabled",
        "use_chan": use_chan,
    }


def calibrate_theme_monitor(
    store: PoolStore,
    *,
    asof: str | None = None,
    max_scan: int = 40,
    stockdb_home: str | None = None,
    grid: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """小样本参数网格：只读扫描，不写池、不改 DEFAULTS。"""
    day = _ymd(asof) or time.strftime("%Y-%m-%d")
    universe = collect_universe(store, max_scan=int(max_scan))
    bars_cache: dict[str, list[dict[str, Any]]] = {}
    for code in universe:
        try:
            bars_cache[code] = _load_bars(
                code, home=stockdb_home, limit=max(60, int(DEFAULTS["lookback"]) + 20),
            )
        except Exception:
            bars_cache[code] = []

    candidates: list[dict[str, Any]] = []
    for i, override in enumerate(grid or list(CALIB_GRID)):
        conf = {**DEFAULTS, **override, "use_chan": False, "max_scan": max_scan}
        n_hits = n_trig = n_weak = 0
        by_pat: dict[str, int] = {}
        for code, bars in bars_cache.items():
            if len(bars) < 10:
                continue
            hit = detect_n_duck(bars, cfg=conf)
            if not hit:
                continue
            n_hits += 1
            pat = str(hit.get("pattern") or "")
            by_pat[pat] = by_pat.get(pat, 0) + 1
            if hit.get("stage") == "triggered":
                n_trig += 1
            if hit.get("weak"):
                n_weak += 1
        n_uni = len(universe)
        stats = {
            "hit_rate": round(n_hits / n_uni, 3) if n_uni else 0.0,
            "n_hits": n_hits,
            "n_triggered": n_trig,
            "n_weak": n_weak,
            "by_pattern": by_pat,
        }
        candidates.append({
            "idx": i,
            "params": {k: conf[k] for k in ("leg_min", "near_pct", "pb_min", "pb_max", "vol_shrink", "neck_range")},
            "is_default": override == CALIB_GRID[1] if len(CALIB_GRID) > 1 else False,
            "stats": stats,
            "score": _score_calib_row(stats),
        })

    ranked = sorted(candidates, key=lambda c: (-float(c["score"]), c["idx"]))
    best = ranked[0] if ranked else None
    return {
        "ok": True,
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "research_only": True,
        "asof": day,
        "n_universe": len(universe),
        "wrote_pools": False,
        "theme_pools_mutated": False,
        "note": "仅推荐，不自动写回 DEFAULTS / 不投影监控池",
        "recommended": best,
        "candidates": ranked,
        "defaults": {k: DEFAULTS[k] for k in ("leg_min", "near_pct", "pb_min", "pb_max", "vol_shrink", "neck_range")},
    }


def _bar_outcome(entry: float, bar: dict[str, Any], stop_pct: float) -> dict[str, Any]:
    """单根 T+1：收盘收益 + 日K近似的止损后回抽假阳。"""
    t1_close = _f(bar.get("close"))
    t1_low = _f(bar.get("low"))
    ret = None
    if t1_close is not None and entry > 0:
        ret = round((t1_close / entry - 1.0) * 100.0, 2)
    stop_px = entry * (1.0 + float(stop_pct) / 100.0)
    fake = bool(
        t1_low is not None
        and t1_close is not None
        and t1_low <= stop_px
        and t1_close > entry
    )
    return {
        "t1_date": _ymd(bar.get("date")),
        "t1_close": t1_close,
        "t1_low": t1_low,
        "t1_ret_pct": ret,
        "t1_fake_bounce": fake,
        "survived": bool(ret is not None and ret >= stop_pct and not fake),
    }


def _replay_first_trigger(
    bars: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    stop_pct: float,
) -> dict[str, Any]:
    """因果回放：只用当时可见 K 判定触发，取最近一次仍有下一根的信号。

    与「进入监控池日」分开。若仅最后一根才触发，回放仍为 pending。
    """
    need = int(cfg.get("swing_w") or 3) * 2 + 8
    for i in range(len(bars) - 2, need - 1, -1):
        hit = detect_n_duck(bars[: i + 1], cfg=cfg)
        if not hit or hit.get("stage") != "triggered":
            continue
        entry = _f(bars[i].get("close"))
        if entry is None or entry <= 0:
            continue
        out = _bar_outcome(entry, bars[i + 1], stop_pct)
        out.update({
            "status": "observed",
            "basis": "latest_trigger",
            "signal_date": _ymd(bars[i].get("date")),
            "pattern": hit.get("pattern"),
            "intent_flag": INTENT_FLAG,
        })
        return out
    return {
        "status": "pending",
        "basis": "latest_trigger",
        "intent_flag": INTENT_FLAG,
        "note": "窗口内最近一次触发之后没有下一根K",
    }


def _build_paper(
    row: dict[str, Any],
    bars: list[dict[str, Any]],
    *,
    day: str,
    stop_pct: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    entry = _f(row.get("entry_close"))
    entered = _ymd(row.get("entered_at") or row.get("entry_date"))
    data_asof = _ymd(bars[-1].get("date")) if bars else ""
    after = [b for b in bars if entered and _ymd(b.get("date")) > entered]
    paper: dict[str, Any] = {
        "asof": day,
        "data_asof": data_asof,
        "entered_at": entered,
        "stop_pct": stop_pct,
        "basis": "pool_entry",
        "intent_flag": INTENT_FLAG,
    }
    if after and entry is not None and entry > 0:
        paper.update(_bar_outcome(entry, after[0], stop_pct))
        paper["status"] = "observed"
        paper["note"] = "池进入日后第一根；日K近似盘中止损；≠实盘"
    else:
        paper["status"] = "pending"
        paper["note"] = f"数据止于 {data_asof or '—'}，进入日 {entered or '—'} 之后尚无K线"
    paper["replay"] = _replay_first_trigger(bars, cfg=cfg, stop_pct=stop_pct)
    return paper


def refresh_monitor_paper_outcomes(
    store: PoolStore,
    *,
    asof: str | None = None,
    stockdb_home: str | None = None,
    stop_pct: float = -3.0,
) -> dict[str, Any]:
    """触发池纸面：池进入日 T+1，外加首次触发的因果回放。不下单。

    假阳：T+1 低点触及 entry*(1+stop/100) 且收盘仍高于进入价（日K近似）。
    同一代码只计一次；重复刷新会替换 paper 证据层。
    """
    ensure_monitor_tree(store)
    day = _ymd(asof) or time.strftime("%Y-%m-%d")
    cfg = {**DEFAULTS, "use_chan": False}
    target_ids = (POOL_N_TRIGGER, POOL_DUCK_BREAK, POOL_MONITOR)
    papers: dict[str, dict[str, Any]] = {}
    bars_cache: dict[str, list[dict[str, Any]]] = {}

    def paper_for(row: dict[str, Any]) -> dict[str, Any] | None:
        code = str(row.get("symbol") or row.get("code") or "")
        entry = _f(row.get("entry_close"))
        entered = _ymd(row.get("entered_at") or row.get("entry_date"))
        if not code or entry is None or not entered:
            return None
        if code in papers:
            return papers[code]
        if code not in bars_cache:
            try:
                bars_cache[code] = _load_bars(code, home=stockdb_home, limit=80)
            except Exception:
                logger.debug("paper bars failed %s", code, exc_info=True)
                bars_cache[code] = []
        built = _build_paper(
            row, bars_cache[code], day=day, stop_pct=stop_pct, cfg=cfg,
        )
        papers[code] = built
        return built

    for pid in target_ids:
        p = store.get(pid)
        if not p:
            continue
        resolved = dict(p.get("resolved") or {})
        rows = list(resolved.get("member_rows") or [])
        if not rows:
            continue
        new_rows: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            r = dict(row)
            if r.get("stage") != "triggered":
                new_rows.append(r)
                continue
            built = paper_for(r)
            if not built:
                new_rows.append(r)
                continue
            r["paper"] = dict(built)
            replay = built.get("replay") or {}
            evidence = [
                e for e in (r.get("evidence") or [])
                if not (isinstance(e, dict) and e.get("layer") == "paper")
            ]
            evidence.append({
                "layer": "paper",
                "claim": "T+1 纸面（池进入 / 最近触发回放）",
                "support": (
                    f"pool={built.get('status')} t1={built.get('t1_date')} "
                    f"ret={built.get('t1_ret_pct')} "
                    f"replay={replay.get('status')} "
                    f"signal={replay.get('signal_date')} "
                    f"replay_ret={replay.get('t1_ret_pct')}"
                ),
            })
            r["evidence"] = evidence
            new_rows.append(r)
        resolved["member_rows"] = new_rows
        resolved["paper_asof"] = day
        resolved["paper_version"] = "monitor_paper_t1_v2"
        store.set_runtime(pid, resolved=resolved)

    observed = [p for p in papers.values() if p.get("status") == "observed"]
    pending = [p for p in papers.values() if p.get("status") == "pending"]
    replays = [
        p for p in papers.values()
        if (p.get("replay") or {}).get("status") == "observed"
    ]
    fake_n = sum(
        1 for p in papers.values()
        if p.get("t1_fake_bounce") or (p.get("replay") or {}).get("t1_fake_bounce")
    )
    data_asof = ""
    for p in papers.values():
        data_asof = max(data_asof, str(p.get("data_asof") or ""))
    return {
        "ok": True,
        "asof": day,
        "data_asof": data_asof,
        "updated_rows": len(observed),
        "pending_rows": len(pending),
        "replay_rows": len(replays),
        "fake_bounce_n": fake_n,
        "n_names": len(papers),
        "stop_pct": stop_pct,
        "pools": list(target_ids),
        "theme_pools_mutated": False,
        "research_only": True,
        "intent_flag": INTENT_FLAG,
        "ranking_integration": "disabled",
    }


__all__ = [
    "VERSION",
    "RULE_VERSION",
    "INTENT_FLAG",
    "DATA_DOMAIN",
    "MONITOR_POOL_IDS",
    "POOL_MONITOR",
    "POOL_ZH",
    "CALIB_GRID",
    "attach_chan_evidence",
    "calibrate_theme_monitor",
    "collect_universe",
    "detect_n_duck",
    "ensure_monitor_tree",
    "is_monitor_pool_id",
    "refresh_monitor_paper_outcomes",
    "swing_pivots",
    "sync_theme_monitor",
]
