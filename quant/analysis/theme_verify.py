"""题材明日验证：假设落盘 → 次日对账 → 统计/导出池。

默认零网络：晋级用本地连板天梯；溢价用可注入 bars 或本地价表。
缺行情显式 missing，不假 PASS。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

METRICS = ("promote", "next_open_premium", "next_close_premium")
_CODE_RE = re.compile(r"^\d{6}$")
_HYP_ID_RE = re.compile(r"^[0-9a-f]{10}$")
_BACKTEST_HINT = "将 portfolio.codes 并入 /api/backtest 或股票池 members；引擎语义不变"


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_code(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _ymd(date8: str) -> str:
    d = str(date8 or "").replace("-", "")[:8]
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(date8)[:10]


def _d8(date: str) -> str:
    return str(date or "").replace("-", "")[:8]


class ThemeVerifyStore:
    """JSON 文件存储：outputs/theme_verify/hyp_*.json + index.json。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def _load_index(self) -> list[str]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return list(data.get("ids") or [])
        except Exception:
            return []

    def _save_index(self, ids: list[str]) -> None:
        self.index_path.write_text(
            json.dumps(
                {"ids": ids, "updated": _now_iso()}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )

    def _path(self, hyp_id: str) -> Path:
        if not _HYP_ID_RE.fullmatch(str(hyp_id or "")):
            raise ValueError("invalid hypothesis id")
        return self.root / f"hyp_{hyp_id}.json"

    def create(
        self,
        *,
        asof: str,
        theme_id: str,
        theme_name: str = "",
        hypothesis: str = "",
        universe: list[str] | None = None,
        metric: str = "promote",
        threshold: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metric = (metric or "promote").strip()
        if metric not in METRICS:
            raise ValueError(f"metric 须为 {METRICS}")
        codes = []
        for c in universe or []:
            code = _norm_code(c)
            if _CODE_RE.match(code):
                codes.append(code)
        if not codes:
            raise ValueError("universe 至少 1 个有效代码")
        asof_ymd = _ymd(asof)
        hyp_id = uuid.uuid4().hex[:10]
        row = {
            "id": hyp_id,
            "asof": asof_ymd,
            "theme_id": theme_id or theme_name or "unknown",
            "theme_name": theme_name or theme_id or "",
            "hypothesis": hypothesis or f"{theme_name or theme_id} 次日可延续",
            "universe": codes,
            "metric": metric,
            "threshold": float(threshold or 0.0),
            "status": "pending",
            "created": _now_iso(),
            "result": None,
            "meta": meta or {},
        }
        self._path(hyp_id).write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ids = self._load_index()
        ids.append(hyp_id)
        self._save_index(ids)
        return row

    def get(self, hyp_id: str) -> dict[str, Any] | None:
        try:
            path = self._path(hyp_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, row: dict[str, Any]) -> dict[str, Any]:
        hyp_id = row["id"]
        self._path(hyp_id).write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return row

    def list(self, *, limit: int = 50, asof: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for hyp_id in reversed(self._load_index()):
            row = self.get(hyp_id)
            if not row:
                continue
            if asof and _d8(row.get("asof") or "") != _d8(asof):
                continue
            rows.append(row)
            if len(rows) >= limit:
                break
        return rows


def next_trade_date(asof: str, available_dates: list[str]) -> str | None:
    """从已有天梯日期列表中找 asof 的下一交易日（YYYYMMDD）。"""
    a = _d8(asof)
    dates = sorted({_d8(d) for d in available_dates if _d8(d)})
    for d in dates:
        if d > a:
            return d
    return None


def ladder_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for r in rows or []:
        code = _norm_code(r.get("code") or "")
        if _CODE_RE.match(code):
            out[code] = r
    return out


def eval_promote(
    code: str,
    *,
    asof_row: dict[str, Any] | None,
    next_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """晋级：次日仍在天梯且连板数 ≥ asof+1；首板次日仍涨停也算命中。"""
    if not asof_row:
        return {
            "code": code,
            "hit": False,
            "missing": True,
            "reason": "asof_not_on_ladder",
            "value": None,
        }
    if not next_row:
        return {
            "code": code,
            "hit": False,
            "missing": False,
            "reason": "not_on_next_ladder",
            "value": 0,
            "asof_lbts": int(asof_row.get("lbts") or 0),
            "next_lbts": 0,
        }
    asof_lb = int(asof_row.get("lbts") or 0)
    next_lb = int(next_row.get("lbts") or 0)
    hit = next_lb >= asof_lb + 1 if asof_lb >= 1 else next_lb >= 1
    return {
        "code": code,
        "hit": bool(hit),
        "missing": False,
        "reason": "promote" if hit else "no_promote",
        "value": next_lb - asof_lb,
        "asof_lbts": asof_lb,
        "next_lbts": next_lb,
    }


def eval_premium(
    code: str,
    *,
    asof_close: float | None,
    next_open: float | None = None,
    next_close: float | None = None,
    metric: str = "next_open_premium",
    threshold: float = 0.0,
) -> dict[str, Any]:
    """次日开/收溢价：(next/asof_close - 1)。缺价 → missing。"""
    if asof_close is None or asof_close <= 0:
        return {
            "code": code,
            "hit": False,
            "missing": True,
            "reason": "missing_asof_close",
            "value": None,
        }
    px = next_open if metric == "next_open_premium" else next_close
    if px is None or px <= 0:
        return {
            "code": code,
            "hit": False,
            "missing": True,
            "reason": "missing_next_price",
            "value": None,
        }
    prem = px / float(asof_close) - 1.0
    return {
        "code": code,
        "hit": prem >= float(threshold),
        "missing": False,
        "reason": "premium",
        "value": round(prem, 6),
        "asof_close": asof_close,
        "next_price": px,
    }


BarsFn = Callable[[str, str, str], dict[str, float] | None]
# bars_fn(code, asof_ymd, next_ymd) -> {asof_close, next_open, next_close} or None


def run_hypothesis(
    hyp: dict[str, Any],
    *,
    asof_ladder: list[dict[str, Any]],
    next_ladder: list[dict[str, Any]] | None,
    next_date: str | None,
    bars_fn: BarsFn | None = None,
) -> dict[str, Any]:
    """对单条假设对账。next_ladder 缺失且 metric=promote → error（非假 PASS）。"""
    metric = hyp.get("metric") or "promote"
    threshold = float(hyp.get("threshold") or 0.0)
    asof_idx = ladder_index(asof_ladder)
    next_idx = ladder_index(next_ladder or [])
    details = []
    missing_n = 0

    if metric == "promote":
        if not next_date or next_ladder is None:
            return {
                "ok": False,
                "error": "next_ladder_missing",
                "message": "次日天梯不存在，无法对账晋级",
                "status": "error",
            }
        for code in hyp.get("universe") or []:
            det = eval_promote(
                code, asof_row=asof_idx.get(code), next_row=next_idx.get(code)
            )
            if det.get("missing"):
                missing_n += 1
            details.append(det)
    else:
        if not next_date:
            return {
                "ok": False,
                "error": "next_date_missing",
                "message": "无下一交易日，无法计算溢价",
                "status": "error",
            }
        if bars_fn is None:
            return {
                "ok": False,
                "error": "bars_provider_missing",
                "message": "溢价指标需要行情提供者（本地 bars / 白名单源）",
                "status": "error",
            }
        asof = hyp.get("asof") or ""
        next_ymd = _ymd(next_date)
        for code in hyp.get("universe") or []:
            bars = bars_fn(code, asof, next_ymd) or {}
            det = eval_premium(
                code,
                asof_close=bars.get("asof_close"),
                next_open=bars.get("next_open"),
                next_close=bars.get("next_close"),
                metric=metric,
                threshold=threshold,
            )
            # 兜底：次日仍在天梯时用 close/prev_close
            if det.get("missing") and code in next_idx and code in asof_idx:
                a_close = float(asof_idx[code].get("close") or 0) or None
                n_close = float(next_idx[code].get("close") or 0) or None
                n_open = (
                    float(
                        next_idx[code].get("open")
                        or next_idx[code].get("prev_close")
                        or 0
                    )
                    or None
                )
                # 若 asof close 空，用 next.prev_close 近似
                if a_close is None:
                    a_close = float(next_idx[code].get("prev_close") or 0) or None
                det = eval_premium(
                    code,
                    asof_close=a_close,
                    next_open=n_open or n_close,
                    next_close=n_close,
                    metric=metric,
                    threshold=threshold,
                )
            if det.get("missing"):
                missing_n += 1
            details.append(det)

    scored = [d for d in details if not d.get("missing")]
    hits = [d for d in scored if d.get("hit")]
    hit_rate = (len(hits) / len(scored)) if scored else None
    status = "done"
    if not scored and missing_n:
        status = "incomplete"  # 全缺行情，不是 PASS
    return {
        "ok": True,
        "status": status,
        "metric": metric,
        "threshold": threshold,
        "next_date": _ymd(next_date) if next_date else None,
        "n_universe": len(hyp.get("universe") or []),
        "n_scored": len(scored),
        "n_hits": len(hits),
        "n_missing": missing_n,
        "hit_rate": round(hit_rate, 4) if hit_rate is not None else None,
        "hit_codes": [d["code"] for d in hits],
        "details": details,
        "ran_at": _now_iso(),
    }


def summarize_stats(
    rows: list[dict[str, Any]],
    *,
    limit_days: int = 20,
    track: str | None = None,
) -> dict[str, Any]:
    """近 N 日假设胜率摘要；按 metric / 题材 / track 聚合。

    track: persist|heat|path|None（None=全部）
    """
    done = [
        r
        for r in rows
        if (r.get("result") or {}).get("status") in ("done", "incomplete")
    ]
    track_key = (track or "").strip().lower() or None
    if track_key:
        done = [
            r
            for r in done
            if str((r.get("meta") or {}).get("track") or "").lower() == track_key
            or (
                track_key == "path"
                and str((r.get("meta") or {}).get("source") or "") == "path_vote"
            )
            or (
                track_key == "persist"
                and str((r.get("meta") or {}).get("source") or "")
                in ("mainline", "persist")
            )
        ]
    # 按 asof 排序取近 limit_days 个交易日的假设
    by_day: dict[str, list] = {}
    for r in done:
        by_day.setdefault(r.get("asof") or "", []).append(r)
    days = sorted(by_day.keys(), reverse=True)[:limit_days]
    subset = [r for d in days for r in by_day[d]]

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        rates = []
        for it in items:
            hr = (it.get("result") or {}).get("hit_rate")
            if hr is not None:
                rates.append(float(hr))
        return {
            "n": len(items),
            "avg_hit_rate": round(sum(rates) / len(rates), 4) if rates else None,
            "with_rate": len(rates),
        }

    by_metric: dict[str, list] = {}
    by_theme: dict[str, list] = {}
    by_dominant: dict[str, list] = {}
    by_track: dict[str, list] = {}
    for r in subset:
        by_metric.setdefault(r.get("metric") or "promote", []).append(r)
        by_theme.setdefault(r.get("theme_name") or r.get("theme_id") or "?", []).append(
            r
        )
        dom = (r.get("meta") or {}).get("dominant") or "na"
        by_dominant.setdefault(str(dom), []).append(r)
        tr = str((r.get("meta") or {}).get("track") or "").strip()
        if not tr:
            src = str((r.get("meta") or {}).get("source") or "")
            if src == "path_vote":
                tr = "path"
            elif src in ("mainline", "persist"):
                tr = "persist"
            else:
                tr = "heat"
        by_track.setdefault(tr, []).append(r)

    return {
        "ok": True,
        "days": days,
        "track": track_key,
        "n_hypotheses": len(subset),
        "overall": _agg(subset),
        "by_metric": {k: _agg(v) for k, v in by_metric.items()},
        "by_theme": {
            k: _agg(v)
            for k, v in sorted(by_theme.items(), key=lambda kv: -len(kv[1]))[:20]
        },
        "by_dominant_dim": {k: _agg(v) for k, v in by_dominant.items()},
        "by_track": {k: _agg(v) for k, v in by_track.items()},
    }


def export_hit_pool(
    rows: list[dict[str, Any]],
    *,
    out_path: str | Path,
    name: str = "theme_verify_hits",
    write_backtest_sample: bool = True,
) -> dict[str, Any]:
    """导出命中代码池（只读 JSON，供股票池/回测手工接入）。

    同目录可选写出 ``sample_*.json``：含 ``portfolio.codes``，可直接喂回测配置。
    """
    codes: list[str] = []
    seen = set()
    sources = []
    asof_dates: list[str] = []
    next_dates: list[str] = []
    for r in rows:
        res = r.get("result") or {}
        for c in res.get("hit_codes") or []:
            if c not in seen:
                seen.add(c)
                codes.append(c)
        sources.append(r.get("id"))
        if r.get("asof"):
            asof_dates.append(str(r["asof"])[:10])
        nd = res.get("next_date") or ""
        if nd:
            next_dates.append(str(nd)[:10])
    payload = {
        "ok": True,
        "name": name,
        "kind": "theme_verify",
        "members": codes,
        "n": len(codes),
        "source_hypotheses": sources,
        "asof_dates": sorted(set(asof_dates)),
        "exported_at": _now_iso(),
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["path"] = str(path)

    if write_backtest_sample and codes:
        stamp = (asof_dates[-1] if asof_dates else "latest").replace("-", "")[:8]
        sample_path = path.parent / f"sample_{stamp}.json"
        # 回测窗口：假设日 → 次日（若有），否则 asof 当日占位
        start = min(asof_dates) if asof_dates else ""
        end = max(next_dates) if next_dates else (max(asof_dates) if asof_dates else "")
        sample = {
            "ok": True,
            "source": "theme_verify",
            "name": name,
            "universe_id": f"theme_verify_{stamp}",
            "universe_version": payload["exported_at"],
            "portfolio": {"codes": codes},
            "codes": codes,
            "start": start,
            "end": end,
            "hint": _BACKTEST_HINT,
            "source_hypotheses": sources,
            "pool_hits_path": str(path),
        }
        sample_path.write_text(
            json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        payload["sample_path"] = str(sample_path)
        payload["sample"] = {
            "start": start,
            "end": end,
            "n": len(codes),
            "universe_id": sample["universe_id"],
        }
    return payload
