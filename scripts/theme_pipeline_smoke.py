"""题材引擎烟雾：事件树 → 轮动 → 雷达五维 → 验证写入/对账（本地零外网）。

用法：
  python scripts/theme_pipeline_smoke.py
  python scripts/theme_pipeline_smoke.py --date 20261113
退出码：0 全绿；1 失败。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import deploy.theme_radar as tr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--skip-verify-run", action="store_true")
    ap.add_argument("--with-path-vote", action="store_true", help="含路径共振投票烟雾")
    args = ap.parse_args()

    d8 = tr._resolve_ladder_date(args.date)
    print(f"[smoke] date={d8} lianban={tr.LIANBAN_DIR}")

    tree = tr.get_event_tree(d8)
    print(
        f"[event_tree] nodes={tree.get('node_count')} "
        f"reason_hit={tree.get('reason_hit')}/{tree.get('zt_total')} "
        f"degraded={tree.get('degraded')}"
    )

    rot = tr.get_theme_rotation(d8, n=5)
    print(
        f"[rotation] n={rot.get('n')} themes={rot.get('theme_count')} "
        f"degraded={rot.get('degraded')} tags={rot.get('tag_summary')}"
    )

    tr.invalidate_cache()
    radar = tr.get_theme_radar(top_n=10, date=d8)
    themes = radar.get("themes") or []
    print(
        f"[radar] themes={len(themes)} score_mode={radar.get('score_mode')} "
        f"zt={radar.get('zt_count')}"
    )
    if themes:
        t0 = themes[0]
        print(
            f"  top={t0.get('name')} score={t0.get('score')} "
            f"dims={bool(t0.get('dims'))} dominant={t0.get('dominant_label')}"
        )

    ok = True
    if tree.get("degraded"):
        print("[warn] event_tree degraded：请先跑 theme_reason_from_tdx.py")
        ok = False
    if not themes:
        print("[fail] radar 无题材")
        ok = False
    elif radar.get("score_mode") == "5d" and not themes[0].get("dims"):
        print("[fail] 五维 dims 缺失")
        ok = False

    pers = tr.get_theme_persistence(date=d8, n=20, top_n=10)
    pst = pers.get("strongest") or {}
    print(
        f"[persistence] ok={pers.get('ok')} n={pers.get('n')} "
        f"top_n={pers.get('top_n')} "
        f"strongest={pst.get('label') or '-'} streak={pst.get('streak')} "
        f"max_streak={pst.get('max_streak')}"
    )
    if not pers.get("ok"):
        print("[fail] persistence ok=false")
        ok = False

    if args.with_path_vote:
        pv = tr.get_path_vote(date=d8)
        st = pv.get("strongest") or {}
        print(
            f"[path_vote] ok={pv.get('ok')} degraded={pv.get('degraded')} "
            f"assigned={pv.get('n_assigned')} top={st.get('theme') or '-'} "
            f"votes={st.get('votes')}"
        )
        if not pv.get("ok"):
            print("[fail] path_vote ok=false")
            ok = False
        elif pv.get("disabled"):
            print("[warn] path_vote disabled")
        # 缺 bar / 无归属 → degraded 可接受，不强制 fail

    # 验证：用 top 题材写一条 promote（若有成分）
    if themes and not args.skip_verify_run:
        name = themes[0]["name"]
        # 从事件树或天梯取几只代码
        codes = []
        for n in tree.get("nodes") or []:
            if (
                name.replace("概念", "") in str(n.get("label") or "")
                or str(n.get("label") or "") in name
            ):
                codes.extend(s["code"] for s in (n.get("stocks") or [])[:5])
        if not codes:
            codes = [s["code"] for s in tr.load_stock_ladder(d8)[:3]]
        created = tr.create_theme_verify(
            asof=d8,
            theme_name=name,
            universe=codes[:5],
            metric="promote",
            meta={"dominant": themes[0].get("dominant"), "smoke": True},
        )
        print(
            f"[verify] create ok={created.get('ok')} "
            f"id={(created.get('hypothesis') or {}).get('id')}"
        )
        if created.get("ok"):
            ran = tr.run_theme_verify(hyp_id=created["hypothesis"]["id"])
            status = (ran.get("ran") or [{}])[0].get("status")
            print(f"[verify] run n={ran.get('n')} status={status}")
            # 次日可能不存在 → error/incomplete 可接受，但不应抛异常
            stats = tr.theme_verify_stats(limit_days=20)
            print(f"[verify] stats hypotheses={stats.get('n_hypotheses')}")

    print("[smoke]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
