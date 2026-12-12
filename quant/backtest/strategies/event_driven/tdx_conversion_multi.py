"""通达信多信号副图 → A 股转换策略（仅 OHLCV 可复现部分）。

源公式为复合副图：画线标签约 2/6/7/8/9/10。本模块只实现不依赖
``HY_INDEXC`` / ``HYBLOCK`` / ``NAMELIKE`` / ``INDEX*`` 的入场信号：

- sig2  (A22): 放量冲高后，底部尖峰回落确认
- sig6  (A34): 中价股整理后，典型价短均线上穿长均线带
- sig7  (A50): 窄幅整理结束后放量突破近高
- sig8  (A63): RSV/KDJ 风格金叉 + 超卖区
- sig9  (A77): 双 EMA 金叉窗口 + 量能金叉 + CR 强于多均线
- sig10 (A89): 高低振幅收敛 + ROC 式动量拐头

无未来函数约定：
- 计算只用 ``bars[0..i]``（含当日收盘后才知道的 OHLCV）
- 默认 ``execution_lag=1``：T 日收盘出信号，最早 T+1 可交易（消除「收盘价当天成交」未来函数）
- ``FORCAST(VOL)`` 仅用至 i 的已完成成交量；不读 i+1
- 浮点 ``CLOSE≈HIGH`` 用相对误差，避免假精确

合成：任一信号触发 → 买入(1)；无默认卖出（转换池候选，卖出另配）。

建仓代理门控（``require_accum_gate=1``，默认开）：
- 有资金字段时：MRS 连续流入 / 当日 MRS 达标，且非天量偏弱出货
- 无资金字段时：用缩量平台 / 非高潮量价作软代理（仍 ≠ 真实主力意图）
- 可选 ``chip_phase`` 字段：派发阶段直接否决

NOT_REAL_INTENT。
"""
from __future__ import annotations

from typing import Any

from .._base import strategy

DEFAULT_PARAMS: dict[str, Any] = {
    "enable_sig2": 1,
    "enable_sig6": 1,
    "enable_sig7": 1,
    "enable_sig8": 1,
    "enable_sig9": 1,
    "enable_sig10": 1,
    "price_lo": 4.0,
    "price_hi": 35.0,
    "min_bars": 120,
    # 1=收盘确认次日可交易；0=同 bar 标记（仅研究，回测有未来函数风险）
    "execution_lag": 1,
    # 建仓代理门控（推断≠真实建仓）
    "require_accum_gate": 1,
    "accum_streak_min": 2,
    "accum_mrs_min": 1.0,
    "accum_vol_window": 20,
    "accum_climax_vol_z": 2.2,
    "accum_close_loc_min": 0.45,
    "accum_dry_up_vol_z": 0.70,
    "accum_block_chip_dist": 1,
    # 无资金字段时的软代理：
    # allow=硬否决后放行；not_climax=非高潮量；dry_up_only=仅缩量；reject=无资金一律否
    "accum_soft_mode": "allow",
}

PARAM_RANGES: dict[str, dict[str, float]] = {
    "price_lo": {"min": 1, "max": 20, "step": 0.5, "default": 4},
    "price_hi": {"min": 10, "max": 100, "step": 1, "default": 35},
    "accum_streak_min": {"min": 1, "max": 10, "step": 1, "default": 2},
    "accum_mrs_min": {"min": 0, "max": 5, "step": 0.5, "default": 1.0},
}

_CHIP_DIST_PHASES = frozenset(
    {
        "派发",
        "高位派发",
        "出货",
        "distribution",
        "DISTRIBUTION",
        "dist",
    }
)


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return v


def _series(bars: list[dict[str, float]], key: str) -> list[float | None]:
    return [_f(b.get(key)) for b in bars]


def _ema(xs: list[float | None], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(xs)
    if n < 1:
        return out
    alpha = 2.0 / (n + 1.0)
    prev: float | None = None
    for i, v in enumerate(xs):
        if v is None:
            out[i] = prev
            continue
        if prev is None:
            prev = v
        else:
            prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _sma(xs: list[float | None], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(xs)
    if n < 1:
        return out
    s = 0.0
    cnt = 0
    buf: list[float | None] = []
    for i, v in enumerate(xs):
        buf.append(v)
        if v is not None:
            s += v
            cnt += 1
        if len(buf) > n:
            old = buf.pop(0)
            if old is not None:
                s -= old
                cnt -= 1
        if len(buf) == n and cnt == n:
            out[i] = s / n
    return out


def _ma(xs: list[float | None], n: int) -> list[float | None]:
    return _sma(xs, n)


def _hhv(xs: list[float | None], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(xs)
    for i in range(len(xs)):
        window = [v for v in xs[max(0, i - n + 1) : i + 1] if v is not None]
        out[i] = max(window) if window else None
    return out


def _llv(xs: list[float | None], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(xs)
    for i in range(len(xs)):
        window = [v for v in xs[max(0, i - n + 1) : i + 1] if v is not None]
        out[i] = min(window) if window else None
    return out


def _ref(xs: list[float | None], k: int) -> list[float | None]:
    if k <= 0:
        return list(xs)
    out: list[float | None] = [None] * len(xs)
    for i in range(k, len(xs)):
        out[i] = xs[i - k]
    return out


def _sma_tdx(xs: list[float | None], n: int, m: int) -> list[float | None]:
    """通达信 SMA(X,N,M)：Y = (M*X + (N-M)*Y')/N。"""
    out: list[float | None] = [None] * len(xs)
    if n < 1:
        return out
    prev: float | None = None
    for i, v in enumerate(xs):
        if v is None:
            out[i] = prev
            continue
        if prev is None:
            prev = v
        else:
            prev = (m * v + (n - m) * prev) / n
        out[i] = prev
    return out


def _cross(a: list[float | None], b: list[float | None]) -> list[bool]:
    out = [False] * len(a)
    for i in range(1, len(a)):
        if a[i] is None or b[i] is None or a[i - 1] is None or b[i - 1] is None:
            continue
        # At this point we know all values are not None
        a_i = a[i]
        b_i = b[i]
        a_prev = a[i - 1]
        b_prev = b[i - 1]
        assert a_i is not None and b_i is not None and a_prev is not None and b_prev is not None
        out[i] = a_prev <= b_prev and a_i > b_i
    return out


def _filter_signal(flags: list[bool], n: int) -> list[bool]:
    """FILTER(X,N)：信号后 N 根内不再重复。"""
    out = [False] * len(flags)
    cool = -10**9
    for i, f in enumerate(flags):
        if f and i - cool > n:
            out[i] = True
            cool = i
    return out


def _count_true(flags: list[bool], i: int, n: int) -> int:
    lo = max(0, i - n + 1)
    return sum(1 for j in range(lo, i + 1) if flags[j])


def _barslast(flags: list[bool]) -> list[int | None]:
    out: list[int | None] = [None] * len(flags)
    last = None
    for i, f in enumerate(flags):
        if f:
            last = i
            out[i] = 0
        elif last is None:
            out[i] = None
        else:
            out[i] = i - last
    return out


def _exist_cross(flags: list[bool], i: int, n: int) -> bool:
    lo = max(0, i - n + 1)
    return any(flags[j] for j in range(lo, i + 1))


def _linreg_forecast(xs: list[float | None], i: int, n: int) -> float | None:
    """近似 FORCAST(X,N)：对 ``xs[i-n+1..i]`` 做线性回归，预测下一期。

    只用到下标 ≤ i 的数据，不含未来 bar。
    """
    if n < 2 or i + 1 < n:
        return None
    ys = xs[i - n + 1 : i + 1]
    if any(v is None for v in ys):
        return None
    vals = [float(v) for v in ys]  # type: ignore[arg-type]
    sx = (n - 1) * n / 2.0
    sy = sum(vals)
    sxx = sum(k * k for k in range(n))
    sxy = sum(k * vals[k] for k in range(n))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return vals[-1]
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    return intercept + slope * n


def _close_eq_high(close: float | None, high: float | None, eps: float = 1e-6) -> bool:
    if close is None or high is None or high == 0:
        return False
    return abs(close - high) <= eps * max(abs(high), 1.0)


def apply_execution_lag(raw: list[int], lag: int) -> list[int]:
    """把收盘信号平移 lag 根 K 线，避免当日收盘价当日成交。"""
    n = len(raw)
    lag_n = max(int(lag), 0)
    if lag_n == 0 or n == 0:
        return list(raw)
    out = [0] * n
    for i in range(lag_n, n):
        out[i] = raw[i - lag_n]
    return out


def _main_flow_of(bar: dict[str, Any]) -> float | None:
    """从单根 K 提取主力净流入代理（元或同单位净额）。缺字段 → None。"""
    for key in ("main_force_inflow", "main_net", "main_flow", "main_force_yi"):
        if bar.get(key) is not None:
            v = _f(bar.get(key))
            if v is None:
                return None
            # main_force_yi：亿元 → 元，便于与 amount 对齐
            if key == "main_force_yi":
                return v * 1e8
            return v
    super_i = _f(bar.get("super_inflow"))
    big_i = _f(bar.get("big_inflow"))
    if super_i is None and big_i is None:
        return None
    return (super_i or 0.0) + (big_i or 0.0)


def _retail_flow_of(bar: dict[str, Any]) -> float | None:
    if bar.get("retail_inflow") is not None:
        return _f(bar.get("retail_inflow"))
    mid_i = _f(bar.get("mid_inflow"))
    small_i = _f(bar.get("small_inflow"))
    if mid_i is None and small_i is None:
        return None
    return (mid_i or 0.0) + (small_i or 0.0)


def _amount_of(bar: dict[str, Any]) -> float | None:
    amt = _f(bar.get("amount"))
    if amt is not None and amt > 0:
        return amt
    # 无成交额时用价×量粗估，仅供 MRS 分母
    close = _f(bar.get("close"))
    vol = _f(bar.get("volume"))
    if vol is None:
        vol = _f(bar.get("vol"))
    if close is None or vol is None or close <= 0 or vol <= 0:
        return None
    return close * vol


def _close_loc(bar: dict[str, Any]) -> float | None:
    h, low, c = _f(bar.get("high")), _f(bar.get("low")), _f(bar.get("close"))
    if h is None or low is None or c is None:
        return None
    rng = h - low
    if rng <= 1e-12:
        return 0.5
    return (c - low) / rng


def _vol_z_at(
    vols: list[float | None],
    i: int,
    window: int,
) -> float | None:
    lo = max(0, i - window + 1)
    hist = [v for v in vols[lo:i] if v is not None and v > 0]
    cur = vols[i]
    if cur is None or cur <= 0 or not hist:
        return None
    avg = sum(hist) / len(hist)
    if avg <= 0:
        return None
    return cur / avg


def compute_accum_gate(
    bars: list[dict[str, float]],
    params: dict[str, Any] | None = None,
) -> list[bool]:
    """建仓代理门控（PIT：仅用 ``bars[0..i]``）。

    通过条件（默认）：
    1. 非天量 + 收盘偏弱（高潮量且 close_loc 偏低 → 否决）
    2. 可选筹码阶段非派发（``chip_phase`` / ``cyq_phase``）
    3. 有资金序列：``main_pos_streak >= streak_min`` 或当日 ``mrs_proxy >= mrs_min``
    4. 无资金序列：缩量平台（vol_z 低）或非高潮量，作为软通过

    返回与 bars 等长的 bool；True = 允许买入信号。
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = len(bars)
    if n == 0:
        return []
    if not int(p.get("require_accum_gate", 1)):
        return [True] * n

    streak_min = max(int(p.get("accum_streak_min", 2)), 1)
    mrs_min = float(p.get("accum_mrs_min", 1.0))
    vol_win = max(int(p.get("accum_vol_window", 20)), 5)
    climax_z = float(p.get("accum_climax_vol_z", 2.2))
    close_loc_min = float(p.get("accum_close_loc_min", 0.45))
    dry_up_z = float(p.get("accum_dry_up_vol_z", 0.70))
    block_chip = bool(int(p.get("accum_block_chip_dist", 1)))
    soft_mode = str(p.get("accum_soft_mode") or "not_climax").strip().lower()

    vols = _series(bars, "volume")
    if all(v is None for v in vols):
        vols = _series(bars, "vol")

    mains: list[float | None] = [_main_flow_of(b) for b in bars]
    retails: list[float | None] = [_retail_flow_of(b) for b in bars]
    amounts: list[float | None] = [_amount_of(b) for b in bars]
    has_any_fund = any(v is not None for v in mains)

    out = [False] * n
    for i in range(n):
        # —— 天量偏弱：否决 ——
        vz = _vol_z_at(vols, i, vol_win)
        loc = _close_loc(bars[i])
        climax_weak = (
            vz is not None
            and vz >= climax_z
            and loc is not None
            and loc <= close_loc_min
        )
        if climax_weak:
            out[i] = False
            continue

        # —— 筹码派发：否决 ——
        if block_chip:
            phase = bars[i].get("chip_phase")
            if phase is None:
                phase = bars[i].get("cyq_phase")
            if phase is not None and str(phase).strip() in _CHIP_DIST_PHASES:
                out[i] = False
                continue

        if has_any_fund and mains[i] is not None:
            # 连续净流入 streak（含当日）
            streak = 0
            for j in range(i, -1, -1):
                m = mains[j]
                if m is not None and m > 0:
                    streak += 1
                else:
                    break
            mrs = None
            amt = amounts[i]
            if amt is not None and amt > 0:
                main_i = mains[i] or 0.0
                retail_i = retails[i]
                if retail_i is None:
                    retail_i = 0.0
                mrs = (main_i - retail_i) / amt * 100.0
            fund_ok = streak >= streak_min or (mrs is not None and mrs >= mrs_min)
            out[i] = bool(fund_ok)
            continue

        # —— 无资金：软代理（硬否决 climax_weak/派发 已处理）——
        dry_up = vz is not None and vz <= dry_up_z
        not_climax = vz is None or vz < climax_z
        if soft_mode in ("reject", "fund_only", "strict"):
            out[i] = False
        elif soft_mode in ("dry_up_only", "dry_up"):
            out[i] = bool(dry_up)
        elif soft_mode in ("not_climax", "quiet"):
            out[i] = bool(dry_up or not_climax)
        else:
            # allow（默认）：硬否决后放行，避免「放量突破」被二次误杀
            out[i] = True
    return out


def compute_signal_flags(
    bars: list[dict[str, float]],
    params: dict[str, Any] | None = None,
) -> dict[str, list[bool]]:
    """返回各子信号布尔序列（与 bars 等长）。"""
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = len(bars)
    empty = {k: [False] * n for k in ("sig2", "sig6", "sig7", "sig8", "sig9", "sig10")}
    if n < int(p["min_bars"]):
        return empty

    high = _series(bars, "high")
    low = _series(bars, "low")
    close = _series(bars, "close")
    open_ = _series(bars, "open")
    vol = _series(bars, "volume")
    if all(v is None for v in vol):
        vol = _series(bars, "vol")

    # —— A11-A18 底部尖峰 ——
    low_ref = _ref(low, 1)
    abs_dl: list[float | None] = []
    for i in range(n):
        li = low[i]
        lri = low_ref[i]
        if li is not None and lri is not None:
            abs_dl.append(abs(li - lri))
        else:
            abs_dl.append(None)

    max_dl: list[float | None] = []
    for i in range(n):
        li = low[i]
        lri = low_ref[i]
        if li is not None and lri is not None:
            max_dl.append(max(li - lri, 0.0))
        else:
            max_dl.append(None)

    sma_abs = _sma_tdx(abs_dl, 3, 1)
    sma_max = _sma_tdx(max_dl, 3, 1)
    a12: list[float | None] = []
    for i in range(n):
        sai = sma_abs[i]
        smi = sma_max[i]
        if sai is not None and smi is not None and smi != 0.0:
            a12.append(sai / smi * 100.0)
        else:
            a12.append(None)
    # A10 压力带简化：用 90 日高低 EMA 混合近似（完整 A1-A10 过重）
    hh90 = _hhv(high, 90)
    ll90 = _llv(low, 90)
    a1 = _ema(hh90, 21)
    a4 = _ema(ll90, 21)
    a10_vals: list[float | None] = []
    for i in range(n):
        a4i = a4[i]
        a1i = a1[i]
        if a4i is not None and a1i is not None:
            a10_vals.append(((a4i or 0.0) * 1.1 + (a1i or 0.0) * 0.6) / 2.0 * 1.738)
        else:
            a10_vals.append(None)
    a10 = _ema(a10_vals, 21)
    a13_raw: list[float | None] = []
    for i in range(n):
        if a12[i] is None:
            a13_raw.append(None)
            continue
        ci = close[i]
        a10i = a10[i]
        if ci is not None and a10i is not None and ci * 1.35 <= a10i:
            a12i = a12[i]
            if a12i is not None:
                a13_raw.append(a12i * 10.0)
            else:
                a13_raw.append(None)
        else:
            a12_val = a12[i]
            if a12_val is not None:
                a13_raw.append(a12_val / 10.0)
            else:
                a13_raw.append(None)
    a13 = _ema(a13_raw, 3)
    a14 = _llv(low, 30)
    a15 = _hhv(a13, 30)
    a17_src: list[float | None] = []
    for i in range(n):
        lo = low[i]
        a14i = a14[i]
        a13i = a13[i]
        a15i = a15[i]
        if lo is not None and a14i is not None and a13i is not None and a15i is not None and lo <= a14i:
            a17_src.append((a13i + a15i * 2.0) / 2.0)
        else:
            a17_src.append(None)
    a17 = [
        (v / 618.0) if v is not None else None
        for v in _ema(a17_src, 3)
    ]
    a18 = [False] * n
    for i in range(2, n):
        a17_i = a17[i]
        a17_im1 = a17[i - 1]
        a17_im2 = a17[i - 2]
        if a17_i is None or a17_im1 is None or a17_im2 is None:
            continue
        if a17_im2 < a17_im1 and a17_i > a17_im1 and a17_i > 0:
            a18[i] = True

    # A20/A21/A22（收盘后才可知 CLOSE/HIGH/VOL；配合 execution_lag 次日交易）
    a20 = [False] * n
    for i in range(1, n):
        ci = close[i]
        cim1 = close[i - 1]
        hi = high[i]
        vi = vol[i]
        if ci is None or cim1 is None or hi is None or vi is None:
            continue
        if cim1 == 0:
            continue
        if ci / cim1 <= 1.048:
            continue
        if not _close_eq_high(ci, hi):
            continue
        f4 = _linreg_forecast(vol, i, 4)
        f12 = _linreg_forecast(vol, i, 12)
        if f4 is None or f12 is None:
            continue
        if 0.2 * f12 <= f4 <= 2.1 * f12:
            a20[i] = True
    a21 = _filter_signal(a20, 28)
    sig2 = [False] * n
    for i in range(1, n):
        # REF(A18,1)>0 AND A18=0 AND A21
        if a18[i - 1] and (not a18[i]) and a21[i]:
            sig2[i] = True

    # A23-A34 中价整理 + 典型价（预计算窗口，避免循环内重复扫未来）
    hh60 = _hhv(high, 60)
    ll60 = _llv(low, 60)
    price_lo = float(p.get("price_lo", 4.0))
    price_hi = float(p.get("price_hi", 35.0))
    a23 = [False] * n
    for i in range(n):
        ci = close[i]
        hh60i = hh60[i]
        ll60i = ll60[i]
        if ci is None or hh60i is None or ll60i is None or ll60i == 0:
            continue
        a23[i] = (price_lo <= ci < price_hi) and (hh60i / ll60i < 3.0) and (i > 10)

    a27 = [False] * n
    for i in range(n):
        # HHVBARS(HIGH,29) in [4,9]
        if i < 28 or high[i] is None:
            continue
        window = high[i - 28 : i + 1]
        valid = [(j, v) for j, v in enumerate(window) if v is not None]
        if not valid:
            continue
        jmax, _ = max(valid, key=lambda x: x[1])
        bars_since = 28 - jmax
        a27[i] = 4 <= bars_since <= 9
    a28 = [a23[i] and a27[i] for i in range(n)]

    typ: list[float | None] = []
    for i in range(n):
        oi = open_[i]
        hi = high[i]
        li = low[i]
        if oi is not None and hi is not None and li is not None:
            typ.append((oi + hi + li) / 3.0)
        else:
            typ.append(None)
    a32 = _ema(typ, 55)
    a33 = _ema(typ, 7)
    sig6 = [False] * n
    for i in range(n):
        if not a28[i]:
            continue
        oi = open_[i]
        ci = close[i]
        a32i = a32[i]
        a33i = a33[i]
        if oi is None or ci is None or a32i is None or a33i is None:
            continue
        if oi < a32i and a33i > a32i and ci >= a33i:
            sig6[i] = True

    # A35-A50 窄幅突破
    typ2: list[float | None] = []
    for i in range(n):
        ci = close[i]
        hi = high[i]
        li = low[i]
        if ci is not None and hi is not None and li is not None:
            typ2.append((ci + hi + li) / 3.0)
        else:
            typ2.append(None)
    a36 = _ema(typ2, 10)
    a37 = _ref(a36, 1)
    a38 = _hhv(_ref(high, 1), 5)
    a39 = _llv(_ref(low, 1), 5)
    a40 = _hhv(_ref(close, 1), 5)
    a41 = _llv(_ref(close, 1), 5)
    a42 = _hhv(_ref(open_, 1), 5)
    a43 = _llv(_ref(open_, 1), 5)
    body_small = [False] * n
    for i in range(n):
        oi = open_[i]
        ci = close[i]
        if oi is None or oi == 0 or ci is None:
            continue
        body_small[i] = abs(100.0 * (oi - ci) / oi) < 1.6
    a46 = [False] * n
    for i in range(n):
        a46[i] = _count_true(body_small, i, 5) == 5
    a47 = [False] * n
    for i in range(1, n):
        a47[i] = a46[i - 1] and (not a46[i])

    above5 = [False] * n
    for i in range(n):
        a36i = a36[i]
        a37i = a37[i]
        mx: float | None = None
        if a36i is not None and a37i is not None:
            mx = max(a36i, a37i)
        elif a36i is not None:
            mx = a36i
        ci = close[i]
        oi = open_[i]
        if mx is None or ci is None or oi is None:
            continue
        above5[i] = ci > mx and oi > mx

    sig7 = [False] * n
    for i in range(n):
        a38i = a38[i]
        a39i = a39[i]
        a40i = a40[i]
        a41i = a41[i]
        a42i = a42[i]
        a43i = a43[i]
        ci = close[i]
        if a38i is None or a39i is None or a40i is None or a41i is None or a42i is None or a43i is None or ci is None:
            continue
        if a39i == 0 or a41i == 0 or a43i == 0:
            continue
        a44 = (a38i / a39i - 1.0) * 100 <= 5.0
        a48 = (a40i / a41i - 1.0) * 100 <= 1.6
        a49 = (a42i / a43i - 1.0) * 100 <= 1.6
        if a44 and a47[i] and a48 and a49 and _count_true(above5, i, 5) == 5 and ci > a38i:
            sig7[i] = True

    # A51-A63 KDJ 风格
    ll9 = _llv(low, 9)
    hh9 = _hhv(high, 9)
    rsv: list[float | None] = []
    for i in range(n):
        ci = close[i]
        ll9i = ll9[i]
        hh9i = hh9[i]
        if ci is not None and ll9i is not None and hh9i is not None and hh9i != ll9i:
            rsv.append((ci - ll9i) / (hh9i - ll9i) * 100.0)
        else:
            rsv.append(None)
    a52 = _sma_tdx(rsv, 3, 1)
    a53 = _sma_tdx(a52, 3, 1)
    a54: list[float | None] = []
    for i in range(n):
        a52i = a52[i]
        a53i = a53[i]
        if a52i is not None and a53i is not None:
            a54.append(3 * a52i - 2 * a53i)
        else:
            a54.append(None)
    ll34 = _llv(low, 34)
    hh34 = _hhv(high, 34)
    a61_vals: list[float | None] = []
    for i in range(n):
        ci = close[i]
        ll34i = ll34[i]
        hh34i = hh34[i]
        if ci is not None and ll34i is not None and hh34i is not None and hh34i != ll34i:
            a61_vals.append(100.0 * (ci - ll34i) / (hh34i - ll34i))
        else:
            a61_vals.append(None)
    a61 = _ema(a61_vals, 3)
    cross_kj = _cross(a54, a52)
    sig8: list[bool] = []
    for i in range(n):
        a61i = a61[i]
        sig8.append(cross_kj[i] and (a61i is not None and a61i <= 10.0))

    # A64-A77 双均 + 量 + CR
    ema5 = _ema(close, 5)
    ema29 = _ema(close, 29)
    cross_e = _cross(ema5, ema29)
    ma_v8 = _ma(vol, 8)
    ma_v89 = _ma(vol, 89)
    cross_v = _cross(ma_v8, ma_v89)
    mid_prev: list[float | None] = []
    for i in range(n):
        if i >= 1:
            hi = high[i - 1]
            li = low[i - 1]
            if hi is not None and li is not None:
                mid_prev.append((hi + li) / 2.0)
            else:
                mid_prev.append(None)
        else:
            mid_prev.append(None)
    up_sum = [0.0] * n
    dn_sum = [0.0] * n
    for i in range(n):
        hi = high[i]
        lo = low[i]
        mp = mid_prev[i]
        if hi is not None and mp is not None:
            u = max(0.0, hi - mp)
        else:
            u = 0.0
        if lo is not None and mp is not None:
            d = max(0.0, mp - lo)
        else:
            d = 0.0
        if i == 0:
            up_sum[i] = u
            dn_sum[i] = d
        else:
            up_sum[i] = up_sum[i - 1] + u
            dn_sum[i] = dn_sum[i - 1] + d
            if i >= 26:
                # rolling 26
                j = i - 26
                hj = high[j]
                lj = low[j]
                mpj = mid_prev[j]
                if hj is not None and mpj is not None:
                    uj = max(0.0, hj - mpj)
                else:
                    uj = 0.0
                if lj is not None and mpj is not None:
                    dj = max(0.0, mpj - lj)
                else:
                    dj = 0.0
                up_sum[i] -= uj
                dn_sum[i] -= dj
    cr = [
        (up_sum[i] / dn_sum[i] * 100.0) if dn_sum[i] > 1e-12 else None
        for i in range(n)
    ]
    # 简化 A72-A75：CR 的多周期均线滞后
    def _cr_ma_lag(period: int) -> list[float | None]:
        m = _ma(cr, period)
        lag = int(period / 2.5) + 1
        return _ref(m, lag)

    c11, c21, c35, c53 = _cr_ma_lag(11), _cr_ma_lag(21), _cr_ma_lag(35), _cr_ma_lag(53)
    sig9 = [False] * n
    for i in range(n):
        if not (_exist_cross(cross_e, i, 4) and _exist_cross(cross_v, i, 3)):
            continue
        ema5i = ema5[i]
        ema29i = ema29[i]
        if ema5i is None or ema29i is None:
            continue
        ema5_prev = ema5[i - 1] if i > 0 else None
        ema29_prev = ema29[i - 1] if i > 0 else None
        # 要求当日 EMA 上行
        if ema5_prev is not None and ema29_prev is not None:
            if not (ema5i > ema5_prev and ema29i > ema29_prev):
                continue
        elif i == 0:
            continue
        cri = cr[i]
        if cri is None:
            continue
        c11_i = c11[i]
        c21_i = c21[i]
        c35_i = c35[i]
        c53_i = c53[i]
        if all(x is not None and cri > x for x in (c11_i, c21_i, c35_i, c53_i)):
            sig9[i] = True

    # A78-A89 收敛 + 动量
    ema5b = _ema(close, 5)
    ema13 = _ema(close, 13)
    cross_up = _cross(ema5b, ema13)
    cross_dn = _cross(ema13, ema5b)
    bl_up = _barslast(cross_up)
    bl_dn = _barslast(cross_dn)
    # 用固定窗口近似区间高低比收敛
    hh5 = _hhv(high, 5)
    ll5 = _llv(low, 5)
    hh13 = _hhv(high, 13)
    ll13 = _llv(low, 13)
    def _ratio_ok(hi: list[float | None], lo: list[float | None], i: int) -> bool:
        hi_i = hi[i]
        lo_i = lo[i]
        if hi_i is None or lo_i is None or lo_i == 0:
            return False
        r = hi_i / lo_i
        return 0.93 <= r <= 1.2

    dc: list[float | None] = []
    for i in range(n):
        if i > 0:
            ci = close[i]
            cim1 = close[i - 1]
            if ci is not None and cim1 is not None:
                dc.append(ci - cim1)
            else:
                dc.append(None)
        else:
            dc.append(None)
    abs_dc = [abs(v) if v is not None else None for v in dc]
    e1 = _ema(dc, 6)
    e2 = _ema(e1, 6)
    a1 = _ema(abs_dc, 6)
    a2 = _ema(a1, 6)
    a88: list[float | None] = []
    for i in range(n):
        e2i = e2[i]
        a2i = a2[i]
        if e2i is not None and a2i is not None and a2i != 0.0:
            a88.append(100.0 * e2i / a2i)
        else:
            a88.append(None)
    ma_a88_2 = _ma(a88, 2)
    cross_a88 = _cross(a88, ma_a88_2)
    sig10 = [False] * n
    for i in range(n):
        if not (
            _ratio_ok(hh5, ll5, i)
            and _ratio_ok(hh13, ll13, i)
        ):
            # A85/A86 用 LL/HH 反比，近似用同样 RANGE
            pass
        # 简化：5/13 高低比收敛
        ok_range = _ratio_ok(hh5, ll5, i) and _ratio_ok(hh13, ll13, i)
        if not ok_range:
            continue
        ll2 = _llv(a88, 2)[i]
        ll7 = _llv(a88, 7)[i]
        a88i = a88[i]
        if ll2 is None or ll7 is None or a88i is None:
            continue
        neg2 = False
        for j in range(max(0, i - 1), i + 1):
            a88j = a88[j]
            if a88j is not None and a88j < 0:
                neg2 = True
                break
        if ll2 == ll7 and neg2 and cross_a88[i]:
            sig10[i] = True

    return {
        "sig2": sig2,
        "sig6": sig6,
        "sig7": sig7,
        "sig8": sig8,
        "sig9": sig9,
        "sig10": sig10,
    }


@strategy(
    category="event",
    name="通达信多信号转换",
    name_en="TDX Conversion Multi",
    description="A股复合副图信号（2/6/7/8/9/10）可复现子集；转换策略池候选",
    suitable=["中价股波段", "突破/超卖反转"],
    avoid=["纯依赖行业/大盘相对强度的段落", "ST/*ST 过滤需在选股层完成"],
    risk_level="high",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    flags = compute_signal_flags(bars, p)
    gate = compute_accum_gate(bars, p)
    n = len(bars)
    raw = [0] * n
    enabled = []
    if int(p.get("enable_sig2", 1)):
        enabled.append("sig2")
    if int(p.get("enable_sig6", 1)):
        enabled.append("sig6")
    if int(p.get("enable_sig7", 1)):
        enabled.append("sig7")
    if int(p.get("enable_sig8", 1)):
        enabled.append("sig8")
    if int(p.get("enable_sig9", 1)):
        enabled.append("sig9")
    if int(p.get("enable_sig10", 1)):
        enabled.append("sig10")
    for i in range(n):
        if any(flags[k][i] for k in enabled) and gate[i]:
            raw[i] = 1
    return apply_execution_lag(raw, int(p.get("execution_lag", 1)))


STRATEGY_ANALYSIS = {
    "name": "通达信多信号·A股转换",
    "style": "event",
    "signal_map": {
        "2": "sig2/A22 放量冲高后底部尖峰回落",
        "6": "sig6/A34 中价整理+典型价短上穿长",
        "7": "sig7/A50 窄幅整理后突破近高",
        "8": "sig8/A63 KDJ风格金叉+超卖",
        "9": "sig9/A77 双EMA+量能+CR强势",
        "10": "sig10/A89 振幅收敛+动量拐头",
    },
    "accum_gate": {
        "intent_flag": "NOT_REAL_INTENT",
        "default": "require_accum_gate=1",
        "rules": [
            "有资金：main_pos_streak≥accum_streak_min 或 mrs_proxy≥accum_mrs_min",
            "天量+收盘偏弱 → 否决（偏出货代理）",
            "chip_phase∈派发 → 否决（可选）",
            "无资金：缩量平台或非高潮量作软通过",
        ],
    },
    "lookahead_fixes": [
        "execution_lag=1：T收盘信号→T+1才可交易，去掉收盘价当日成交",
        "FORCAST/HHV/LLV/EMA 仅用 bars[0..i]，不读未来K线",
        "CLOSE=HIGH 改为相对误差判定（仍属收盘确认）",
        "accum_gate 仅用 bars[0..i] 资金/量价字段",
    ],
    "skipped": [
        "A90-A109 行业/大盘相对强度与画图文本（需 HY_INDEXC/INDEXC/HYBLOCK）",
        "NAMELIKE(3/4) ST 名称过滤（选股层处理）",
        "完整 A1-A10 六通道加权（用 90 日高低 EMA 近似 A10）",
    ],
    "module": "quant.backtest.strategies.event_driven.tdx_conversion_multi",
}
