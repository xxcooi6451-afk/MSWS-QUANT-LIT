from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Final

from ..exceptions import ConfigurationError

STRATEGY_TYPES: Final[tuple[str, ...]] = (
    "ma_cross", "macd", "kdj", "rsi", "boll")

DEFAULT_PARAMS: Final[dict[str, dict[str, int]]] = {
    "ma_cross": {"short": 5, "long": 20},
    "macd": {"fast": 12, "slow": 26, "sig": 9},
    "kdj": {"n": 9, "m1": 3, "m2": 3},
    "rsi": {"n": 14, "low": 30, "high": 70},
    "boll": {"n": 20, "k": 2},
}


class StrategyParser:
    def __init__(self, llm: Callable[[str], str] | None = None):
        self._llm = llm

    @staticmethod
    def _normalize_rule_text(text: str) -> str | None:
        if not isinstance(text, str) or not text.strip():
            return None
        return text.upper().replace(" ", "")

    def _parse_kdj(self, normalized: str, text: str) -> dict[str, Any] | None:
        if "KDJ" not in normalized and "RSV" not in normalized:
            return None

        period = 9
        match = (
            re.search(r"KDJ\s*\((\d{1,3})", normalized)
            or re.search(r"HHV\([A-Z]*,(\d{1,3})\)", normalized)
        )
        if match:
            period = int(match.group(1))
        return {
            "name": f"KDJ {period}/3/3 策略",
            "type": "kdj",
            "params": {"n": period, "m1": 3, "m2": 3},
            "desc": f"由 KDJ 公式解析: {text[:40]}",
        }

    def _parse_rsi(self, normalized: str, text: str) -> dict[str, Any] | None:
        if "RSI" not in normalized:
            return None

        period, low, high = 14, 30, 70
        match = re.search(r"RSI\s*\(?\s*(?:C(?:LOSE)?\s*,\s*)?(\d{1,3})", normalized)
        if match:
            period = int(match.group(1))

        lows = [int(value) for value in re.findall(r"(\d+)(?:\s*超卖|\s*以下买)", text)]
        if lows:
            low = lows[0]
        highs = [int(value) for value in re.findall(r"(\d+)(?:\s*超买|\s*以上卖)", text)]
        if highs:
            high = highs[0]
        return {
            "name": f"RSI{period} 反转({low}/{high})",
            "type": "rsi",
            "params": {"n": period, "low": low, "high": high},
            "desc": f"由 RSI 公式解析: {text[:40]}",
        }

    def _parse_boll(self, normalized: str, text: str) -> dict[str, Any] | None:
        if "BOLL" not in normalized and "布林" not in text:
            return None

        period, multiplier = 20, 2
        period_match = re.search(r"BOLL\s*(?:\(|，|,)?\s*(?:N\s*=?)?(\d{1,3})", normalized)
        if period_match:
            period = int(period_match.group(1))
        multiplier_match = re.search(r"(?:K|P)\s*=?\s*(\d)", normalized)
        if multiplier_match:
            multiplier = int(multiplier_match.group(1))
        return {
            "name": f"布林 {period}/{multiplier} 通道策略",
            "type": "boll",
            "params": {"n": period, "k": multiplier},
            "desc": f"由 BOLL 公式解析: {text[:40]}",
        }

    def _parse_macd(self, normalized: str, text: str) -> dict[str, Any] | None:
        is_macd = "MACD" in normalized or "DIF" in normalized or "DEA" in normalized
        if not is_macd:
            return None

        periods = sorted({
            int(value)
            for value in re.findall(r"EMA\((?:CLOSE|C)\s*,\s*(\d{1,3})\)", normalized)
        })
        fast, slow, signal = 12, 26, 9
        if len(periods) >= 2:
            fast, slow = periods[0], periods[-1]

        match = re.search(
            r"MACD\((?:CLOSE\s*,)?(\d{1,3})\s*,(\d{1,3})(?:\s*,(\d{1,3}))?\)",
            normalized,
        )
        if match:
            fast = int(match.group(1))
            slow = int(match.group(2))
            signal = int(match.group(3) or 9)
        return {
            "name": f"MACD {fast}/{slow}/{signal} 策略",
            "type": "macd",
            "params": {"fast": fast, "slow": slow, "sig": signal},
            "desc": "由通达信 MACD 公式解析生成",
        }

    def _parse_ma_cross(self, normalized: str, text: str) -> dict[str, Any] | None:
        periods = sorted({
            int(value)
            for value in re.findall(r"MA\((?:CLOSE|C|收盘价)\s*,\s*(\d{1,3})\)", normalized)
        })
        if len(periods) < 2:
            return None

        short, long_period = periods[0], periods[-1]
        has_cross = any(
            token in text
            for token in ("上穿", "下穿", "金叉", "死叉")
        ) or "CROSS" in normalized
        if has_cross:
            name = f"{short}/{long_period} 均线交叉策略"
            description = f"由通达信公式解析生成: {text[:40]}"
        else:
            name = f"{short}/{long_period} 均线策略"
            description = f"由公式解析生成: {text[:40]}"
        return {
            "name": name,
            "type": "ma_cross",
            "params": {"short": short, "long": long_period},
            "desc": description,
        }

    def parse_rule(self, text: str) -> dict[str, Any] | None:
        normalized = self._normalize_rule_text(text)
        if normalized is None:
            return None

        for parser in (
            self._parse_kdj,
            self._parse_rsi,
            self._parse_boll,
            self._parse_macd,
            self._parse_ma_cross,
        ):
            result = parser(normalized, text)
            if result is not None:
                return result
        return None

    def parse(self, text: str, *, allow_llm: bool = True) -> dict[str, Any]:
        rule = self.parse_rule(text)
        if rule is not None:
            return rule
        if not allow_llm or self._llm is None:
            raise ConfigurationError("规则解析未命中且 LLM fallback 不可用，无法解析策略描述")
        try:
            raw = self._llm(text)
        except Exception as exc:
            raise ConfigurationError(f"LLM 调用失败: {exc}") from exc
        return self.normalize_llm_output(raw, fallback_name=text[:12])

    @staticmethod
    def normalize_llm_output(raw: Any, fallback_name: str = "") -> dict[str, Any]:
        if isinstance(raw, dict):
            parsed = raw
        else:
            content = str(raw).strip().strip("`")
            if content.lower().startswith("json"):
                content = content[4:].strip()
            parsed = StrategyParser._decode_llm_json(content)

        if not isinstance(parsed, dict):
            raise ConfigurationError("未能解析策略描述，请换个说法")
        strategy_type_raw = parsed.get("type")
        strategy_type: str = strategy_type_raw if isinstance(strategy_type_raw, str) and strategy_type_raw in STRATEGY_TYPES else "ma_cross"
        params_raw = parsed.get("params")
        params: dict[str, Any] = params_raw if isinstance(params_raw, dict) else {}
        normalized_params = {
            key: StrategyParser._number_or_default(params, key, default)
            for key, default in DEFAULT_PARAMS[strategy_type].items()
        }
        name = str(parsed.get("name") or fallback_name).strip() or "我的策略"
        return {
            "name": name,
            "type": strategy_type,
            "params": normalized_params,
            "desc": str(parsed.get("desc") or ""),
        }

    @staticmethod
    def _decode_llm_json(content: str) -> Any:
        try:
            return json.loads(content)
        except Exception:
            match = re.search(r"\{[\s\S]*\}", content)
            if not match:
                raise ConfigurationError("未能解析策略描述，请换个说法") from None
            try:
                return json.loads(match.group(0))
            except Exception:
                raise ConfigurationError("未能解析策略描述，请换个说法") from None

    @staticmethod
    def _number_or_default(params: dict[str, Any], key: str, default: int) -> int | float:
        try:
            value = float(params.get(key, default))
            return int(value) if value == int(value) else value
        except Exception:
            return default
