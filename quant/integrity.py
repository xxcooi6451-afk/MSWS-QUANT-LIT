from .events import check_partial_order
from .exceptions import LookAheadViolation, PITViolation


def _signal_invariant(factor_observation_time, factor_available_time, signal_time):
    """F10 信号时间链：observation <= available <= signal。"""
    if not (factor_observation_time <= factor_available_time <= signal_time):
        raise LookAheadViolation(
            f"signal 时间链违反：observation={factor_observation_time} "
            f"available={factor_available_time} signal={signal_time}"
        )


def _order_invariant(signal_time, submitted_time):
    """F10 订单时间：signal_time <= submitted_time（相等合法，IFC §30）。"""
    if signal_time > submitted_time:
        raise LookAheadViolation(
            f"order 提交早于信号：signal={signal_time} "
            f"submitted={submitted_time}"
        )


def _fill_invariants(
    fill_time, fill_price, quantity, signal_time, submitted_time, allowed_bar_times
):
    """F12 成交硬失败：
    - fill_time <= signal_time → LookAheadViolation
    - submitted_time 已知时必须 < fill_time
    - fill_price 非正 → LookAheadViolation
    - 给出合法 bar 时刻表时，fill_time 必须落在其中（价格必须来自对应 bar）
    """
    if signal_time and fill_time <= signal_time:
        raise LookAheadViolation(
            f"fill_time <= signal_time（未来成交）: "
            f"signal={signal_time} fill={fill_time}"
        )
    if submitted_time and submitted_time >= fill_time:
        raise LookAheadViolation(
            f"submitted_time 必须严格早于 fill_time: "
            f"submitted={submitted_time} fill={fill_time}"
        )
    if fill_price is None or fill_price <= 0:
        raise LookAheadViolation(f"fill_price 非法: {fill_price!r}")
    if quantity is not None and quantity <= 0:
        raise LookAheadViolation(f"fill quantity 非法: {quantity!r}")
    if allowed_bar_times is not None and fill_time not in allowed_bar_times:
        raise LookAheadViolation(
            f"fill_time 不在合法 bar 时刻表内（价格时间戳 != 成交 bar）: {fill_time}"
        )


class LookAheadDetector:
    def __init__(self):
        self.violations = []

    def check_signals_vs_fills(self, trades, bar_dates):
        latest_close = bar_dates[-1] + "T23:59:59" if bar_dates else "9999"
        for t in trades:
            try:
                check_partial_order(
                    t["signal_time"],
                    t["submitted_time"],
                    t["fill_time"],
                    t.get("valuation_time") or t["fill_time"],
                )
            except LookAheadViolation as e:
                self.violations.append(str(e))
            if t["signal_time"] > latest_close:
                self.violations.append(f"signal_time 超出数据范围: {t}")

    def ok(self):
        return not self.violations

    # ── F12 四个薄入口（raise 语义：硬失败直接抛异常）────────────────────

    def validate_signal(self, signal):
        """signal：factor_observation_time <= factor_available_time <= signal_time。"""
        _signal_invariant(
            signal.factor_observation_time,
            signal.factor_available_time,
            signal.signal_time,
        )
        return True

    def validate_order(self, order):
        """order：signal_time <= submitted_time（相等合法，IFC §30）。"""
        _order_invariant(order.signal_time, order.submitted_time)
        return True

    def validate_fill(self, fill, *, allowed_bar_times=None):
        """fill：fill_time <= signal_time 即 LookAheadViolation；
        fill 价格时间戳必须等于对应成交 bar。"""
        _fill_invariants(
            fill.fill_time,
            fill.fill_price,
            fill.quantity,
            fill.signal_time,
            fill.submitted_time,
            allowed_bar_times,
        )
        return True

    def validate_data_access(self, requested_as_of, simulation_time):
        """数据访问：requested_as_of > simulation_time → PITViolation。"""
        if requested_as_of > simulation_time:
            raise PITViolation(
                f"requested_as_of 超出 simulation_time: "
                f"as_of={requested_as_of} sim={simulation_time}"
            )
        return True


class IntegrityGate:
    """F19：五项硬失败 + 三态裁决 + 软分项定级。

    硬失败（任一 → verdict=FAIL、score=0.0、grade=D/validity=INVALID，
    且不再计算 Strategy Score）：
      LookAheadViolation / PITViolation / SurvivorshipViolation /
      ReproducibilityError / SnapshotIntegrityError

    UNKNOWN ≠ PASS：证据缺失（mark_unknown）→ verdict=UNKNOWN、score=None。
    软分项 score < THRESHOLD → grade=D / validity=INVALID（verdict=FAIL）。
    """

    THRESHOLD = 85.0
    LOOKAHEAD = 0
    PIT = 1
    SURVIVORSHIP = 2
    REPRODUCIBILITY = 3
    SNAPSHOT = 4

    CATEGORY_BY_EXCEPTION = {
        "LookAheadViolation": LOOKAHEAD,
        "DataLookAheadError": LOOKAHEAD,
        "PITViolation": PIT,
        "SurvivorshipViolation": SURVIVORSHIP,
        "ReproducibilityError": REPRODUCIBILITY,
        "SnapshotIntegrityError": SNAPSHOT,
        "SnapshotError": SNAPSHOT,
    }

    @classmethod
    def category_of(cls, exc):
        """异常实例或类型名 → 硬失败类目；未识别返回 None。"""
        name = exc if isinstance(exc, str) else type(exc).__name__
        return cls.CATEGORY_BY_EXCEPTION.get(name)

    def __init__(self):
        self._hard = {}  # category → [reason, ...]
        self._unknown = []  # [reason, ...]  证据缺失，无法给出 PASS/FAIL

    def hard_fail(self, category, reason):
        """任一 violation → 硬 FAIL（IFC §8；ACC §8 Integrity Gate）。"""
        self._hard.setdefault(category, []).append(reason)

    def mark_unknown(self, reason):
        """证据缺失，Gate 无法给出 PASS/FAIL 结论（IFC §8；ACC §8）。
        UNKNOWN ≠ PASS：证据不充分时不得认定通过，必须转人工。
        与硬失败互斥：有硬失败时 UNKNOWN 不再单独出现。
        """
        self._unknown.append(reason)

    def gate(self, soft_signals, reason_text):
        # —— 硬失败优先（任何一条 → 硬 FAIL，软分项不再计分）——
        if self._hard:
            details = "; ".join(
                "{}: {}".format(k, "; ".join(v)) for k, v in sorted(self._hard.items())
            )
            return {
                "verdict": "FAIL",
                "integrity_status": "FAILED",
                "score": 0.0,
                "grade": "D",
                "validity": "INVALID",
                "reasons": reason_text + " | 硬失败: " + details,
            }

        # —— UNKNOWN：证据缺失，不得当 PASS，转人工 ——
        if self._unknown:
            unknown_detail = "; ".join(self._unknown)
            return {
                "verdict": "UNKNOWN",
                "integrity_status": "UNKNOWN",
                "score": None,
                "grade": None,
                "validity": "UNKNOWN",
                "reasons": reason_text + " | 证据缺失: " + unknown_detail,
            }

        # —— 软分项计分 ——
        checks = [
            ("snapshot_completeness", "snapshot_id 存在且 payload 已留存"),
            ("universe_version_present", "universe_version 已声明（P0 UNKNOWN 过渡）"),
            ("execution_timing_declared", "execution_timing 已声明"),
            ("seed_fixed", "random_seed 已固定"),
        ]
        score = 0.0
        missing = []
        for key, label in checks:
            if soft_signals.get(key):
                score += 25.0
            else:
                missing.append(label)
        verdict = "PASS" if score >= self.THRESHOLD else "FAIL"
        detail = (
            reason_text
            if not missing
            else (reason_text + " | 软项缺失: " + "; ".join(missing)).strip(" |")
        )
        status = "VERIFIED" if verdict == "PASS" else "FAILED"
        # score < 85 → D/INVALID（F29）
        if verdict == "PASS":
            grade, validity = "A", "VALID"
        else:
            grade, validity = "D", "INVALID"
        return {
            "verdict": verdict,
            "integrity_status": status,
            "score": score,
            "grade": grade,
            "validity": validity,
            "reasons": detail,
        }
