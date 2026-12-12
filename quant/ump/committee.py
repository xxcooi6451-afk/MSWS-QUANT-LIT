"""综合裁决：把主裁（聚类）、边裁（阈值规则）与二级裁判合起来做最终判断。

对标 abu 第 16 节给出的改进路径之「组织裁判进行更复杂的综合裁决」：

- ``mode="any"``：任一裁判判拦截即拦截（保守，默认）
- ``mode="all"``：所有裁判都判拦截才拦截（宽松）
- ``mode="meta"``：交给二级裁判 :class:`quant.ump.hierarchy.MetaJudge`，
  由它**从历史命中模式里学出来的方式**决定主裁/边裁怎么配合

与 ``UmpMain`` / ``EdgeJudge`` 暴露同样的 ``decide()`` 接口，因此可以直接
替换 :class:`quant.ump.plugin.UmpRiskPlugin` 里的模型。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from quant.exceptions import ConfigurationError

from .edge import EdgeJudge
from .hierarchy import MetaJudge
from .main import UmpDecision, UmpMain


@dataclass
class UmpCommittee:
    """主裁 + 边裁的最终裁决。"""

    main: UmpMain | None = None
    edges: EdgeJudge | None = None
    meta: MetaJudge | None = None
    mode: str = "any"
    blocked_by: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("any", "all", "meta"):
            raise ConfigurationError(
                "UmpCommittee.mode 只能是 'any' / 'all' / 'meta'")
        if self.main is None and self.edges is None and self.meta is None:
            raise ConfigurationError("UmpCommittee 至少需要主裁、边裁或二级裁判之一")
        if self.mode == "meta" and self.meta is None:
            raise ConfigurationError("mode='meta' 需要提供二级裁判（MetaJudge）")

    @property
    def feature_names(self) -> tuple[str, ...]:
        names: set[str] = set()
        if self.main is not None:
            names.update(self.main.feature_names)
        if self.edges is not None:
            names.update(self.edges.feature_names)
        if self.meta is not None:
            names.update(self.meta.feature_names)
        return tuple(sorted(names))

    def decide(self, features) -> UmpDecision:
        if self.mode == "meta":
            assert self.meta is not None      # __post_init__ 已保证
            decision = self.meta.decide(features)
            if decision.block:
                self.blocked_by["meta"] = self.blocked_by.get("meta", 0) + 1
            return decision

        parts: list[tuple[str, UmpDecision]] = []
        if self.main is not None:
            parts.append(("main", self.main.decide(features)))
        if self.edges is not None:
            parts.append(("edge", self.edges.decide(features)))

        if self.mode == "any":
            blockers = [(src, dec) for src, dec in parts if dec.block]
            if blockers:
                for src, _ in blockers:
                    self.blocked_by[src] = self.blocked_by.get(src, 0) + 1
                return UmpDecision(
                    block=True,
                    reason=" | ".join(f"[{src}] {dec.reason}"
                                      for src, dec in blockers),
                    cluster=blockers[0][1].cluster,
                )
            return UmpDecision(block=False, reason="committee:allow")

        if all(dec.block for _, dec in parts):
            for src, _ in parts:
                self.blocked_by[src] = self.blocked_by.get(src, 0) + 1
            return UmpDecision(
                block=True,
                reason=" | ".join(f"[{src}] {dec.reason}" for src, dec in parts),
                cluster=parts[0][1].cluster,
            )
        return UmpDecision(block=False, reason="committee:not_all_agree")

    # ── 持久化：目录下分别存主裁与边裁 ───────────────────────────────────

    def dump(self, directory: str | Path) -> Path:
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        manifest: dict = {"version": 1, "mode": self.mode}
        if self.main is not None:
            self.main.dump(base / "main.json")
            manifest["main"] = "main.json"
        if self.edges is not None:
            self.edges.dump(base / "edges.json")
            manifest["edges"] = "edges.json"
        if self.meta is not None:
            self.meta.dump(base / "meta.json")
            manifest["meta"] = "meta.json"
        (base / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return base

    @classmethod
    def load(cls, directory: str | Path) -> UmpCommittee:
        base = Path(directory)
        manifest_path = base / "manifest.json"
        if not manifest_path.exists():
            raise ConfigurationError(f"缺少综合裁决清单: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        main = UmpMain.load(base / manifest["main"]) if manifest.get("main") else None
        edges = (EdgeJudge.load(base / manifest["edges"])
                 if manifest.get("edges") else None)
        meta = (MetaJudge.load(base / manifest["meta"])
                if manifest.get("meta") else None)
        return cls(main=main, edges=edges, meta=meta,
                   mode=manifest.get("mode", "any"))
