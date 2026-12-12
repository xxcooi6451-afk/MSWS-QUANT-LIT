"""IFC-R3 §3.13 / ACC §5：Legacy 基线 field_source 一致性契约。

Legacy 引擎无原生 signal/order/fill 概念；
若声明某字段 source=reconstructed，必须确实存在且不得冒充原生事件。
ACC §5 要求：reconstructed 字段不得作为"旧引擎产生了该事件"的证据。
"""
import json
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden"
LEGACY = GOLDEN_DIR / "expected" / "legacy.json"
NEXT_OPEN = GOLDEN_DIR / "expected" / "next_open.json"


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


# —— field_sources 中声明的每个 key，必须在 payload 中存在（不可声明无中生有）——
EXPECTED_FIELDS = {"signals", "trades", "equity_curve", "metrics"}


class TestLegacyFieldSourceConsistency:
    """Legacy 基线：field_sources 声明与 payload 实际结构必须一致。"""

    def test_all_declared_field_sources_exist(self):
        """field_sources 声明的每个 key 都必须在 payload 中存在。"""
        legacy = _load(LEGACY)
        meta = legacy.get("meta", {})
        declared = set(meta.get("field_sources", {}).keys())
        payload_keys = set(legacy.keys()) - {"meta", "scenario"}
        missing = declared - payload_keys
        assert not missing, (
            f"field_sources 声明了 {missing}，但 payload 中不存在"
            f"（IFC §3.13，字段血缘须与实际一致）"
        )

    def test_all_payload_fields_declared(self):
        """payload 中每个非 meta/scenario 字段，都必须在 field_sources 中有归属。"""
        legacy = _load(LEGACY)
        meta = legacy.get("meta", {})
        payload_keys = set(legacy.keys()) - {"meta", "scenario"}
        declared = set(meta.get("field_sources", {}).keys())
        undeclared = payload_keys - declared
        assert not undeclared, (
            f"payload 含未声明 source 的字段: {undeclared}"
            f"（IFC §3.13，字段血缘须显式标注）"
        )

    def test_reconstructed_fields_empty_legacy(self):
        """Legacy 基线：reconstructed_fields 应为空（legacy 引擎无原生 orders/fills）。"""
        legacy = _load(LEGACY)
        reconstructed = legacy.get("meta", {}).get("reconstructed_fields", [])
        assert reconstructed == [], (
            f"Legacy 声明了 reconstructed_fields={reconstructed}，"
            "但 legacy 引擎无原生 orders/fills，不应标注为重建"
            "（ACC §5：不得冒充原生事件）"
        )

    def test_no_orders_fills_in_legacy_payload(self):
        """Legacy 基线 payload 不含 orders/fills（与 reconstructed_fields=[] 一致）。"""
        legacy = _load(LEGACY)
        assert "orders" not in legacy, \
            "Legacy payload 含 orders 字段但 reconstructed_fields=[]：矛盾"
        assert "fills" not in legacy, \
            "Legacy payload 含 fills 字段但 reconstructed_fields=[]：矛盾"

    def test_legacy_signals_source_is_native_generator(self):
        """signals 必须标注 source=native_generator（由 core.signals_ma 直接产生）。"""
        legacy = _load(LEGACY)
        src = legacy.get("meta", {}).get("field_sources", {})
        assert src.get("signals") == "native_generator", (
            "signals 必须 source=native_generator"
            "（ACC §5：由 core.signals_ma 直接产生，非 reconstructed）"
        )

    def test_legacy_engine_fields_source_is_native_engine(self):
        """trades/equity_curve/metrics 必须 source=native_engine（legacy 引擎原生）。"""
        legacy = _load(LEGACY)
        src = legacy.get("meta", {}).get("field_sources", {})
        for field in ("trades", "equity_curve", "metrics"):
            assert src.get(field) == "native_engine", (
                f"{field} 必须 source=native_engine"
            )


class TestNextOpenFieldSourceConsistency:
    """Next-Open 基线（V2 CORRECTNESS_BASELINE）：field_source 一致性。"""

    def test_all_declared_field_sources_exist(self):
        next_open = _load(NEXT_OPEN)
        meta = next_open.get("meta", {})
        declared = set(meta.get("field_sources", {}).keys())
        payload_keys = set(next_open.keys()) - {"meta", "scenario"}
        missing = declared - payload_keys
        assert not missing, f"field_sources 声明了不存在的字段: {missing}"

    def test_reconstructed_fields_empty_next_open(self):
        """Next-Open 基线：reconstructed_fields 应为空（V2 原生 orders/fills）。"""
        next_open = _load(NEXT_OPEN)
        reconstructed = next_open.get("meta", {}).get("reconstructed_fields", [])
        assert reconstructed == [], (
            f"Next-Open 声明了 reconstructed_fields={reconstructed}，"
            "V2 引擎有原生 orders/fills，不应标注为重建"
        )

    def test_all_payload_fields_declared(self):
        next_open = _load(NEXT_OPEN)
        payload_keys = set(next_open.keys()) - {"meta", "scenario"}
        declared = set(next_open.get("meta", {}).get("field_sources", {}).keys())
        undeclared = payload_keys - declared
        assert not undeclared, f"未声明 source 的字段: {undeclared}"

    def test_timing_invariant_declared(self):
        """Next-Open 基线必须声明 timing_invariant（ACC §6.3）。"""
        next_open = _load(NEXT_OPEN)
        invariant = next_open.get("meta", {}).get("timing_invariant", "")
        assert invariant, \
            "next_open 基线 meta 必须声明 timing_invariant（ACC §6.3）"
        assert "fill_time" in invariant and "signal_time" in invariant, \
            "timing_invariant 须明确声明 fill_time 与 signal_time 关系"


class TestBaselineCrossValidation:
    """双基线互相校验：标签互不混淆、timing 不变式存在。"""

    def test_legacy_validation_status_is_reference_only(self):
        legacy = _load(LEGACY)
        assert legacy["meta"]["validation_status"] == "REFERENCE_ONLY"

    def test_next_open_validation_status_is_correctness_baseline(self):
        next_open = _load(NEXT_OPEN)
        assert next_open["meta"]["validation_status"] == "CORRECTNESS_BASELINE"

    def test_next_open_has_full_timing_fields(self):
        """Next-Open trades 必须含 signal_time / submitted_time / fill_time。"""
        next_open = _load(NEXT_OPEN)
        for t in next_open.get("trades", []):
            assert "signal_time" in t, "next_open trade 缺 signal_time"
            assert "submitted_time" in t, "next_open trade 缺 submitted_time"
            assert "fill_time" in t, "next_open trade 缺 fill_time"

    def test_legacy_has_no_timing_fields(self):
        """Legacy trades 不含 next_open 专用时序字段（无原生 orders/fills）。"""
        legacy = _load(LEGACY)
        for t in legacy.get("trades", []):
            assert "signal_time" not in t, \
                "Legacy trade 含 signal_time，但 legacy 引擎无原生 orders/fills"
            assert "fill_time" not in t, \
                "Legacy trade 含 fill_time，但 legacy 引擎无原生 orders/fills"
