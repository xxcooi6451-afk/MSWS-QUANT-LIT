"""P4-1 审计日志：API 操作结构化落 JSONL。

- 每个 /api/* 请求一行 JSON，按日切分 audit-YYYYMMDD.jsonl。
- 只记元数据与请求体 key 列表，绝不写 value/token（脱敏红线）。
- 追加写 + 模块级锁，线程安全；写异常记到 stderr。
- MEDIUM-3: 自动清理超过 90 天的历史文件。
"""
import json
import logging
import os
import sys
import threading
import time

_log = logging.getLogger(__name__)

_lock = threading.Lock()

# MEDIUM-3: 日志保留天数（可由环境变量覆盖）
_RETENTION_DAYS = int(os.environ.get('VIBE_AUDIT_RETENTION_DAYS', 90))


class AuditLogger:
    def __init__(self, base_dir):
        self.base_dir = base_dir

    def _file_for(self, ts):
        day = time.strftime('%Y%m%d', time.localtime(ts))
        return os.path.join(self.base_dir, f'audit-{day}.jsonl')

    def log(self, **event):
        try:
            with _lock:
                os.makedirs(self.base_dir, exist_ok=True)
                ts = event.get('ts') or time.time()
                # 统一兜底：事件缺 ts/ts_iso 时自动补齐（时间线分析依赖 ts_iso，调用点无需重复传）
                event.setdefault('ts', ts)
                event.setdefault('ts_iso', time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(ts)))
                fp = self._file_for(ts)
                line = json.dumps(event, ensure_ascii=False)
                with open(fp, 'a', encoding='utf-8') as f:
                    f.write(line + '\n')
                # MEDIUM-3: 每 1000 次写入触发一次轮转检查（避免每次都扫描目录）
                self._maybe_rotate()
        except Exception as exc:
            print(f"[audit_log] write failed: {exc} (event keys={list(event.keys())})", file=sys.stderr)
            _log.warning("audit_log write failed: %s", exc)

    def _maybe_rotate(self):
        """每 N 次调用触发一次轮转清理（约每日一次）。

        不在每次 log() 中扫描，避免 I/O 开销。
        """
        # 用模块级计数器，在锁内操作
        _rotate_counter = getattr(AuditLogger, '_rotate_counter', 0) + 1
        AuditLogger._rotate_counter = _rotate_counter
        if _rotate_counter < 1000:
            return
        # 重置计数器，清理过期文件
        AuditLogger._rotate_counter = 0
        self._cleanup_old()

    def _cleanup_old(self):
        """删除 base_dir 中超过 RETENTION_DAYS 的 audit-*.jsonl 文件。"""
        cutoff = time.time() - _RETENTION_DAYS * 86400
        cleaned = 0
        try:
            for fn in os.listdir(self.base_dir):
                if not fn.startswith('audit-') or not fn.endswith('.jsonl'):
                    continue
                fp = os.path.join(self.base_dir, fn)
                try:
                    if os.path.getmtime(fp) < cutoff:
                        os.remove(fp)
                        cleaned += 1
                except OSError:
                    pass
        except OSError:
            pass
        if cleaned:
            _log.info("audit_log: cleaned %d old files (retention=%dd)",
                      cleaned, _RETENTION_DAYS)


def read_recent(base_dir, limit=50, min_status=400, days=2):
    """倒序读取最近 days 天审计日志中 status>=min_status 的行（坏行跳过）。

    只读，绝不写文件；任何单行解析失败忽略。
    """
    out = []
    today = time.time()
    for i in range(days):
        day = time.strftime('%Y%m%d',
                            time.localtime(today - i * 86400))
        fp = os.path.join(base_dir, f'audit-{day}.jsonl')
        try:
            with open(fp, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if (e.get('status') or 0) >= min_status:
                        out.append(e)
        except OSError:
            continue
    out.sort(key=lambda e: e.get('ts') or 0, reverse=True)
    return out[:limit]


def summarize(base_dir, days=2):
    """A-1：返回最近 days 天按 event 分组的计数统计。

    Returns:
        dict: {event_name: count, ...}
    """
    out = {}
    today = time.time()
    for i in range(days):
        day = time.strftime('%Y%m%d', time.localtime(today - i * 86400))
        fp = os.path.join(base_dir, f'audit-{day}.jsonl')
        try:
            with open(fp, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    ev = e.get('event') or e.get('method', 'unknown')
                    out[ev] = out.get(ev, 0) + 1
        except OSError:
            continue
    return out


def query_events(base_dir, days=2, event=None, ip=None, limit=100):
    """A-1: 按 event / ip 过滤返回最近 days 天的事件。

    Args:
        event: 事件名精确匹配（None = 不过滤）
        ip: 客户端 IP 精确匹配（None = 不过滤）
        limit: 上限（已夹紧到 [1, 500]）

    Returns:
        list[dict]: 按 ts 倒序的事件列表
    """
    out = []
    today = time.time()
    for i in range(days):
        day = time.strftime('%Y%m%d', time.localtime(today - i * 86400))
        fp = os.path.join(base_dir, f'audit-{day}.jsonl')
        try:
            with open(fp, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if event and (e.get('event') or '') != event:
                        continue
                    if ip and (e.get('ip') or '') != ip:
                        continue
                    out.append(e)
        except OSError:
            continue
    out.sort(key=lambda e: e.get('ts') or 0, reverse=True)
    return out[:max(1, min(limit, 500))]
