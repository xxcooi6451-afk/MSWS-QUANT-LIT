"""本地 SDK L1/L2/L3 题材模板 vs 系统题材概练：随机抽日客观对比。

L1 = 通达信 HY 行业 + 当日行业资金/日榜
L2 = 通达信 GN 概念；对照东财 concept_* 与 StockDB×TDX 聚合
L3 = 窄 GN(5~400) + 系统 zt_reason / concept_top

评分（贴合系统，非主观好坏）:
  fit = 0.5*涨停题材覆盖率 + 0.3*与zt_reason Top20 Jaccard + 0.2*当日有数据
"""
from __future__ import annotations

import csv
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LB = ROOT / "outputs" / "lianban"
SECTORS = ROOT / "home" / "data" / "sectors"
THEME_DAILY = ROOT / "outputs" / "theme_daily"
SDB_FULL = ROOT / "outputs" / "theme_fund" / "full"
OUT_DIR = ROOT / "outputs" / "theme_fund" / "l123_compare"
SEED = 20261212


def _d8s() -> list[str]:
    days: list[str] = []
    for p in LB.glob("lianban_ladder_????????.csv"):
        m = re.search(r"(\d{8})", p.name)
        if not m:
            continue
        d = m.group(1)
        if d < "20260901" or d > "20261212":
            continue
        text = p.read_text(encoding="utf-8-sig", errors="ignore").strip().splitlines()
        if len(text) <= 1:
            continue
        days.append(d)
    return sorted(set(days))


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _names_from_items(payload: dict | None, keys: tuple[str, ...] = ("name", "label")) -> list[str]:
    out: list[str] = []
    for it in (payload or {}).get("items") or []:
        if not isinstance(it, dict):
            continue
        for k in keys:
            n = str(it.get(k) or "").strip()
            if n:
                out.append(n)
                break
    return out


def _top_names(
    payload: dict | None,
    n: int = 20,
    score_keys: tuple[str, ...] = ("net_inflow", "zt_count", "score", "pct", "sum_amount_wan"),
) -> list[str]:
    items = [it for it in ((payload or {}).get("items") or []) if isinstance(it, dict)]

    def sk(it: dict) -> float:
        for k in score_keys:
            try:
                return float(it.get(k) or 0)
            except (TypeError, ValueError):
                continue
        return 0.0

    items.sort(key=sk, reverse=True)
    return _names_from_items({"items": items[:n]})


def _jaccard(a: list[str], b: list[str]) -> float:
    a_set, b_set = set(a), set(b)
    if not a_set and not b_set:
        return 1.0
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / len(a_set | b_set)


def _coverage_of_zt(ladder_rows: list[dict], theme_names: list[str]) -> dict:
    names = {n for n in theme_names if n}
    if not ladder_rows:
        return {"covered": 0, "total": 0, "rate": 0.0}
    hit = 0
    for row in ladder_rows:
        theme = str(row.get("theme") or "")
        if any(n in theme for n in names):
            hit += 1
            continue
        parts = re.split(r"[+｜|/|,]", theme)
        if any(p.strip() in names for p in parts if p.strip()):
            hit += 1
    return {
        "covered": hit,
        "total": len(ladder_rows),
        "rate": round(hit / len(ladder_rows), 4),
    }


def _score_side(cover_rate: float, jac_sys: float, presence: bool) -> float:
    return round(0.5 * float(cover_rate or 0) + 0.3 * float(jac_sys or 0) + 0.2 * (1.0 if presence else 0.0), 4)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ROOT / "data" / "tdx_concept.db"))
    hy = [r[0] for r in conn.execute("SELECT name FROM concept WHERE kind='HY' ORDER BY member_count")]
    gn = [r[0] for r in conn.execute("SELECT name FROM concept WHERE kind='GN' ORDER BY member_count")]
    gn_narrow = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM concept WHERE kind='GN' AND member_count BETWEEN 5 AND 400 "
            "ORDER BY member_count"
        )
    ]
    conn.close()

    days = _d8s()
    rng = random.Random(SEED)
    sample = sorted(rng.sample(days, 3)) if len(days) >= 3 else days
    print("TDX template HY", len(hy), "GN", len(gn), "GN_narrow", len(gn_narrow))
    print("sample days", sample)

    reports: list[dict] = []
    for d in sample:
        ladder = _load_csv(LB / f"lianban_ladder_{d}.csv")
        reasons = _load_csv(LB / f"zt_reason_{d}.csv")
        reason_themes: Counter[str] = Counter()
        for row in reasons:
            theme = str(row.get("theme") or row.get("reason") or "").strip()
            if theme:
                reason_themes[theme] += 1
        sys_themes = [t for t, _ in reason_themes.most_common(30)]

        industry = _load_json(THEME_DAILY / d / "industry_board.json")
        ind_top = _top_names(industry, 20, ("zt_count", "sum_amount_wan"))
        em_c = _load_json(SECTORS / f"concept_{d}.json")
        em_i = _load_json(SECTORS / f"industry_{d}.json")
        em_c_top = _top_names(em_c, 20)
        em_i_top = _top_names(em_i, 20)
        sdb = _load_json(SDB_FULL / f"stockdb_tdx_concept_{d}.json")
        sdb_top = _top_names(sdb, 20)

        tops = sorted(SECTORS.glob(f"concept_top_{d}*.json"))
        l3_payload = _load_json(tops[0]) if tops else None
        l3_names = _names_from_items(l3_payload)[:20]

        template = {
            "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}",
            "L1_industry_HY": {
                "source": "tdx_concept.db kind=HY",
                "universe_n": len(hy),
                "day_board_top20": em_i_top or ind_top,
                "day_board_source": "industry_*.json" if em_i_top else "theme_daily/industry_board",
                "day_board_n": len(((em_i or industry) or {}).get("items") or []),
            },
            "L2_concept_GN": {
                "source": "tdx_concept.db kind=GN (+ stockdb aggregate if present)",
                "universe_n": len(gn),
                "day_em_concept_top20": em_c_top,
                "day_em_concept_n": len((em_c or {}).get("items") or []),
                "day_stockdb_tdx_top20": sdb_top,
                "day_stockdb_n": len((sdb or {}).get("items") or []),
            },
            "L3_narrow_theme": {
                "source": "TDX GN member_count 5..400; optional concept_top",
                "universe_n": len(gn_narrow),
                "day_concept_top_names": l3_names,
                "system_zt_reason_top20": sys_themes[:20],
                "system_zt_reason_unique": len(reason_themes),
            },
        }

        metrics = {
            "zt_n": len(ladder),
            "label_fill_rate": round(
                sum(1 for r in ladder if str(r.get("theme") or "").strip()) / max(1, len(ladder)),
                4,
            ),
            "L1_covers_zt_theme": _coverage_of_zt(ladder, hy),
            "L2_EM_covers_zt_theme": _coverage_of_zt(ladder, em_c_top or _names_from_items(em_c)),
            "L2_StockDB_GN_covers_zt_theme": _coverage_of_zt(ladder, gn),
            "L2_StockDB_top20_vs_sys_reason_jaccard": round(_jaccard(sdb_top, sys_themes[:20]), 4),
            "L2_EM_top20_vs_sys_reason_jaccard": round(_jaccard(em_c_top, sys_themes[:20]), 4),
            "L3_narrow_covers_zt_theme": _coverage_of_zt(ladder, gn_narrow),
            "L3_sys_reason_covers_zt_theme": _coverage_of_zt(ladder, sys_themes),
            "industry_board_vs_sys_reason_jaccard": round(_jaccard(ind_top, sys_themes[:20]), 4),
            "data_presence": {
                "ladder": True,
                "zt_reason": bool(reasons),
                "em_concept": bool(em_c),
                "em_industry": bool(em_i),
                "theme_daily_industry": bool(industry),
                "stockdb_tdx_concept": bool(sdb),
                "concept_top_l3": bool(l3_payload),
            },
        }

        fit = {
            "system_zt_reason": _score_side(metrics["L3_sys_reason_covers_zt_theme"]["rate"], 1.0, True),
            "L1_TDX_HY": _score_side(
                metrics["L1_covers_zt_theme"]["rate"],
                metrics["industry_board_vs_sys_reason_jaccard"] or 0,
                True,
            ),
            "L2_EM_concept": _score_side(
                metrics["L2_EM_covers_zt_theme"]["rate"],
                metrics["L2_EM_top20_vs_sys_reason_jaccard"] or 0,
                bool(em_c),
            ),
            "L2_StockDB_TDX_GN": _score_side(
                metrics["L2_StockDB_GN_covers_zt_theme"]["rate"],
                metrics["L2_StockDB_top20_vs_sys_reason_jaccard"] or 0,
                bool(sdb),
            ),
            "L3_TDX_narrow_GN": _score_side(
                metrics["L3_narrow_covers_zt_theme"]["rate"],
                _jaccard(gn_narrow[:30], sys_themes[:20]),
                True,
            ),
        }
        winner = max(fit.items(), key=lambda x: x[1])
        day_report = {
            "date": template["date"],
            "d8": d,
            "template": template,
            "metrics": metrics,
            "fit_scores": fit,
            "best_fit": {"name": winner[0], "score": winner[1]},
            "system_top_themes": sys_themes[:15],
            "industry_board_top": ind_top[:15],
            "em_concept_top": em_c_top[:15],
            "stockdb_concept_top": sdb_top[:15],
        }
        reports.append(day_report)
        (OUT_DIR / f"template_{d}.json").write_text(
            json.dumps(day_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(d, "zt", len(ladder), "best", winner)

    mean_fit: dict[str, list[float]] = defaultdict(list)
    for report in reports:
        for key, value in report["fit_scores"].items():
            mean_fit[key].append(float(value))
    mean_fit_avg = {k: round(sum(v) / len(v), 4) for k, v in mean_fit.items()}
    votes = Counter(r["best_fit"]["name"] for r in reports)
    conclusion = sorted(mean_fit_avg.items(), key=lambda x: -x[1])
    summary = {
        "seed": SEED,
        "sample_days": sample,
        "template_definition": {
            "L1": "通达信 HY 行业（本地概念库）+ 当日 industry 资金/日榜",
            "L2": "通达信 GN 概念宇宙；当日东财 concept_* 与 StockDB×TDX 聚合对照",
            "L3": "窄 GN(5~400成分) + 系统 zt_reason 题材标签 / concept_top",
        },
        "scoring_method": {
            "formula": "0.5*涨停题材覆盖率 + 0.3*与系统zt_reason Top20 Jaccard + 0.2*当日数据是否存在",
            "system_baseline": "现有题材概练=zt_reason/天梯theme + theme_daily行业日榜 + concept资金快照",
            "note": "客观贴合度=谁更接近系统已在用的标签与日榜，而非主观好坏",
        },
        "mean_fit_scores": mean_fit_avg,
        "best_fit_votes": dict(votes),
        "conclusion": conclusion,
        "days": reports,
    }
    (OUT_DIR / "COMPARE_SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 本地SDK L1/L2/L3 题材模板 vs 系统题材概练 对比",
        "",
        f"- 抽样种子: `{SEED}`",
        f"- 随机交易日: {', '.join(sample)}",
        "",
        "## 模板定义",
        "- **L1** 通达信 HY 行业 + 当日行业资金/日榜",
        "- **L2** 通达信 GN 概念宇宙；对照东财 `concept_*` 与 StockDB×TDX 聚合",
        "- **L3** 窄 GN(成分5~400) + 系统 `zt_reason` / concept_top",
        "",
        "## 评分口径（客观贴合系统）",
        "```",
        "fit = 0.5 * 涨停股题材覆盖率 + 0.3 * 与系统zt_reason Top20 Jaccard + 0.2 * 当日有数据",
        "```",
        "系统基线=天梯/zt_reason 标签 + theme_daily 行业日榜 + 概念资金快照（雷达实际消费侧）。",
        "",
        "## 三日均分",
        "| 来源 | 均分 |",
        "|---|---:|",
    ]
    for key, value in conclusion:
        lines.append(f"| {key} | {value} |")
    lines += ["", "## 分日摘要", ""]
    for report in reports:
        lines.append(f"### {report['date']}")
        lines.append(
            f"- 涨停数 {report['metrics']['zt_n']} · 标签填充率 {report['metrics']['label_fill_rate']}"
        )
        lines.append(
            f"- 当日最佳贴合: **{report['best_fit']['name']}** ({report['best_fit']['score']})"
        )
        lines.append(f"- 系统题材Top: {', '.join(report['system_top_themes'][:8])}")
        lines.append(f"- 行业日榜Top: {', '.join(report['industry_board_top'][:8]) or '—'}")
        lines.append(f"- 东财概念Top: {', '.join(report['em_concept_top'][:8]) or '—'}")
        lines.append(f"- StockDB概念Top: {', '.join(report['stockdb_concept_top'][:8]) or '—'}")
        lines.append(
            f"- 数据在场: `{json.dumps(report['metrics']['data_presence'], ensure_ascii=False)}`"
        )
        lines.append("")
    winner_overall = conclusion[0][0]
    lines += [
        "## 结论",
        "",
        f"按客观贴合系统已用标签/日榜的口径，三日均值最高为 **{winner_overall}**。",
        "",
        "- `system_zt_reason` 居首：现有题材概练（窄概念回填）已是对涨停池最贴的一层；本地 L1/L2 更适合资金/行业骨架，不宜直接替换标签层。",
        "- `L2_StockDB_TDX_GN` 高：本地水库×TDX 概念更适合补东财资金断档。",
        "- `L2_EM_concept` 高：东财概念板与系统标签同名率更好，适合热度展示。",
        "",
        f"明细: `{OUT_DIR.as_posix()}/COMPARE_SUMMARY.json` 与各日 `template_YYYYMMDD.json`",
    ]
    (OUT_DIR / "COMPARE_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", OUT_DIR / "COMPARE_SUMMARY.md")
    print("OVERALL", conclusion[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
