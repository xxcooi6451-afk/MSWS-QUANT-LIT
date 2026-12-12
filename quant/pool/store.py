import contextlib
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Final

from quant.exceptions import ConfigurationError

LOGGER = logging.getLogger(__name__)

KINDS: Final[tuple[str, ...]] = ("backtest", "predict", "theme")
_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


def _now():
    return int(time.time())


def _new_id():
    return "p_" + uuid.uuid4().hex[:12]


def _norm_code(code):
    if code is None:
        return ""
    c = str(code).strip().lower().replace(" ", "")
    if not c:
        return c
    for p in ("sh", "sz", "bj"):
        if c.startswith(p):
            return c
    if c[0] == "6":
        return "sh" + c
    if c[0] in ("0", "3"):
        return "sz" + c
    if c[0] in ("4", "8"):
        return "bj" + c
    return c


def normalize_codes(codes):
    out, seen = [], set()
    for c in codes or []:
        n = _norm_code(c)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


class PoolStore:
    def __init__(self, path):
        self.path = path
        self._lock = threading.RLock()
        Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)

    def _load(self):
        # 并发写盘时 Windows 上偶发读到半截 JSON；先短重试，避免误隔离整库
        last_exc: BaseException | None = None
        for attempt in range(3):
            try:
                with Path(self.path).open(encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict) and isinstance(d.get("items"), list):
                    return d
                LOGGER.warning("池文件结构非法，已按损坏处理: %s", self.path)
                self._quarantine_corrupt_file()
                return {"version": 1, "items": []}
            except FileNotFoundError:
                return {"version": 1, "items": []}
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                LOGGER.warning(
                    "池文件无法解析(%s)，已隔离原文件: %s", last_exc, self.path
                )
                self._quarantine_corrupt_file()
                return {"version": 1, "items": []}
        return {"version": 1, "items": []}

    def _quarantine_corrupt_file(self):
        """把无法解析的池文件改名留存，避免下一次写入直接覆盖丢失。"""
        try:
            backup = f"{self.path}.corrupt.{_now()}"
            Path(self.path).replace(backup)
            LOGGER.warning("损坏的池文件已备份为 %s", backup)
        except OSError:
            LOGGER.exception("隔离损坏池文件失败: %s", self.path)

    def _save(self, data):
        path = Path(self.path)
        directory = path.resolve().parent
        prefix = f"{path.name}."
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=directory,
                prefix=prefix,
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp = f.name
                json.dump(data, f, ensure_ascii=False, indent=2)
            Path(tmp).replace(self.path)
        except BaseException:
            if tmp:
                with contextlib.suppress(OSError):
                    Path(tmp).unlink()
            raise

    def list_pools(self, kind=None):
        with self._lock:
            items = self._load()["items"]
        if kind:
            items = [p for p in items if p.get("kind") == kind]
        return [dict(p) for p in items]

    def get(self, pool_id):
        for p in self._load()["items"]:
            if p.get("id") == pool_id:
                return dict(p)
        return None

    def children(self, pool_id):
        return [p for p in self.list_pools() if p.get("parent_id") == pool_id]

    def chain(self, pool_id):
        items = {p["id"]: p for p in self._load()["items"]}
        chain, cur = [], items.get(pool_id)
        guard = 0
        while cur and guard < 64:
            chain.append(cur)
            guard += 1
            pid = cur.get("parent_id")
            cur = items.get(pid) if pid else None
        chain.reverse()
        return chain

    def create(
        self,
        kind,
        name,
        parent_id=None,
        members=None,
        filters=None,
        strategy=None,
        backtest_cfg=None,
        linked_pool_id=None,
        desc="",
        pool_id=None,
        tags=None,
    ):
        if kind not in KINDS:
            raise ConfigurationError(f"kind 必须是 {KINDS}，收到 {kind!r}")
        name = str(name or "").strip()
        if not name:
            raise ConfigurationError("name 不能为空")
        if pool_id is not None:
            pid = str(pool_id).strip()
            if not _ID_RE.match(pid):
                raise ConfigurationError(f"非法 pool_id: {pool_id!r}")
        else:
            pid = _new_id()
        with self._lock:
            data = self._load()
            items = data["items"]
            if any(p.get("id") == pid for p in items):
                raise ConfigurationError(f"pool_id 已存在: {pid}")
            parent = None
            if parent_id:
                parent = next((p for p in items if p["id"] == parent_id), None)
                if parent is None:
                    raise ConfigurationError(f"父池不存在: {parent_id}")
                if parent.get("kind") != kind:
                    raise ConfigurationError(
                        "父子池 kind 必须一致（backtest/predict/theme 不可混挂）"
                    )
            if linked_pool_id:
                linked = next((p for p in items if p["id"] == linked_pool_id), None)
                if linked is None:
                    raise ConfigurationError(f"关联池不存在: {linked_pool_id}")
                if linked.get("kind") == kind:
                    raise ConfigurationError("linked_pool_id 必须指向另一类型的池")
            ts = _now()
            pool = {
                "id": pid,
                "name": name,
                "kind": kind,
                "version": 1,
                "parent_id": parent_id or None,
                "members": normalize_codes(members),
                "filters": list(filters or []),
                "strategy": dict(strategy) if isinstance(strategy, dict) else None,
                "backtest_cfg": dict(backtest_cfg or self._default_backtest_cfg()),
                "linked_pool_id": linked_pool_id or None,
                "desc": str(desc or ""),
                "tags": list(tags or []),
                "created": ts,
                "updated": ts,
                "resolved": None,
                "last_backtest": None,
                "optimize_meta": None,
                "roster": {},
            }
            items.append(pool)
            self._save(data)
            return dict(pool)

    def update(self, pool_id, patch, expected_version=None):
        allowed = {
            "name",
            "parent_id",
            "members",
            "filters",
            "strategy",
            "backtest_cfg",
            "linked_pool_id",
            "desc",
        }
        with self._lock:
            data = self._load()
            for i, p in enumerate(data["items"]):
                if p["id"] != pool_id:
                    continue
                current_version = p.get("version", 1)
                if expected_version is not None and expected_version != current_version:
                    raise ConfigurationError(
                        f"expected_version={expected_version!r} 与当前 version={current_version!r} 不匹配"
                    )
                for k, v in patch.items():
                    if k not in allowed:
                        continue
                    if k == "members":
                        v = normalize_codes(v)
                        try:
                            from quant.pool.member_stats import sync_roster

                            p["roster"] = sync_roster(p.get("roster"), v)
                        except Exception:
                            LOGGER.exception("sync_roster on update failed pool=%s", pool_id)
                    if k == "parent_id" and v:
                        items = {q["id"]: q for q in data["items"]}
                        anc, cur, guard = set(), items.get(v), 0
                        while cur and guard < 64:
                            anc.add(cur["id"])
                            guard += 1
                            pid = cur.get("parent_id")
                            cur = items.get(pid) if pid else None
                        if pool_id in anc:
                            raise ConfigurationError("不能把池子挂到自己的子孙节点下")
                        target = items.get(v)
                        if target is None:
                            raise ConfigurationError(f"父池不存在: {v}")
                        if target.get("kind") != p.get("kind"):
                            raise ConfigurationError("父子池 kind 必须一致")
                    p[k] = v
                p["updated"] = _now()
                p["version"] = current_version + 1
                data["items"][i] = p
                self._save(data)
                return dict(p)
        raise ConfigurationError(f"池不存在: {pool_id}")

    def set_runtime(self, pool_id, **fields):
        with self._lock:
            data = self._load()
            for i, p in enumerate(data["items"]):
                if p["id"] != pool_id:
                    continue
                for k in ("resolved", "last_backtest", "optimize_meta", "roster"):
                    if k in fields:
                        p[k] = fields[k]
                p["updated"] = _now()
                data["items"][i] = p
                self._save(data)
                return dict(p)
        raise ConfigurationError(f"池不存在: {pool_id}")

    def apply_patches(self, patches):
        """一次性写入多个池的 members/resolved，避免选日切快照时反复读写大文件。

        patches: iterable of {"id": str, "members"?: list, "resolved"?: dict}
        返回成功更新的池 id 列表。
        """
        if not patches:
            return []
        with self._lock:
            data = self._load()
            by_id = {p["id"]: (i, p) for i, p in enumerate(data["items"])}
            updated = []
            now = _now()
            for patch in patches:
                if not isinstance(patch, dict):
                    continue
                pid = patch.get("id")
                if not pid or pid not in by_id:
                    continue
                i, p = by_id[pid]
                touched = False
                if "members" in patch and patch["members"] is not None:
                    p["members"] = normalize_codes(patch["members"])
                    p["version"] = int(p.get("version") or 1) + 1
                    try:
                        from quant.pool.member_stats import sync_roster

                        asof = None
                        if isinstance(patch.get("resolved"), dict):
                            asof = patch["resolved"].get("asof") or patch["resolved"].get("date")
                        p["roster"] = sync_roster(p.get("roster"), p["members"], asof=asof)
                    except Exception:
                        LOGGER.exception("sync_roster on apply_patches failed pool=%s", pid)
                    touched = True
                for k in ("resolved", "last_backtest", "optimize_meta", "roster"):
                    if k in patch and patch[k] is not None:
                        p[k] = patch[k]
                        touched = True
                if not touched:
                    continue
                p["updated"] = now
                data["items"][i] = p
                updated.append(pid)
            if updated:
                self._save(data)
            return updated

    def delete(self, pool_id, cascade=True):
        with self._lock:
            data = self._load()
            items = data["items"]
            existing = {p["id"] for p in items}
            if pool_id not in existing:
                return []
            ids = {pool_id}
            if cascade:
                changed = True
                while changed:
                    changed = False
                    for p in items:
                        if p["id"] in ids:
                            continue
                        if p.get("parent_id") in ids:
                            ids.add(p["id"])
                            changed = True
            else:
                if any(p.get("parent_id") == pool_id for p in items):
                    raise ConfigurationError("该池存在子池，请先删除子池或使用 cascade")
            data["items"] = [p for p in items if p["id"] not in ids]
            for p in data["items"]:
                if p.get("linked_pool_id") in ids:
                    p["linked_pool_id"] = None
            self._save(data)
            return sorted(ids)

    def tree(self, kind=None):
        items = self.list_pools(kind)
        by_parent = {}
        for p in items:
            by_parent.setdefault(p.get("parent_id") or "", []).append(p)

        def build(node):
            node = dict(node)
            node["children"] = [
                build(c)
                for c in sorted(
                    by_parent.get(node["id"], []), key=lambda x: x.get("created", 0)
                )
            ]
            return node

        roots = [p for p in items if not p.get("parent_id")]
        roots.sort(key=lambda x: x.get("created", 0))
        return [build(r) for r in roots]

    @staticmethod
    def _default_backtest_cfg():
        return {
            "start": "2023-01-01",
            "end": time.strftime("%Y-%m-%d"),
            "cash": 100000,
            "fee_rate": 0.0003,
            "slippage_rate": 0.001,
            "mode": "equal_weight",
            "top_n": 5,
            "rebalance_every": 20,
        }
