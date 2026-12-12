"""deploy/agent — 阿祖 Agent 的 deploy 层装配（依赖方向 deploy → quant/agent）。

把只读工具（查行情 / 查回测结果 / 查板块雷达 / 查多因子归因 / 查统一看板）实现并注册进
quant.agent 的 ToolRegistry，同时装配 IntentRouter 路由规则。

本包所在的 deploy 层可以依赖 deploy/core、deploy/sector_radar、deploy/runs；
quant/agent 框架层不允许反向依赖 deploy（分层约束：deploy → quant，禁止反向）。

依赖注入：core / sector_radar / runs_dir 由 app_server 传入，
避免 import-timing 耦合，也便于独立测试。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from quant.agent import IntentRouter, RouteRule, Tool, ToolError, ToolRegistry

_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


# ── 工具实现（deploy 层） ─────────────────────────────────────────────────────

def _fmt_number(v: float, nd: int = 2) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_percent(v: float) -> str:
    try:
        return f"{float(v):+.2%}"
    except (TypeError, ValueError):
        return "-"


def _quote_tool(core) -> Tool:
    """查行情：给定 6 位代码，返回实时报价文本。"""

    def _extract(raw: str) -> dict:
        m = _CODE_RE.search(raw)
        if not m:
            raise ToolError("请提供 6 位股票代码（例如 600519），再帮你查行情。")
        return {"code": m.group(1)}

    def _execute(code: str) -> str:
        c = core.norm_code(code)
        try:
            q = core.tencent_quotes([c]).get(c, {})
        except Exception as e:
            raise ToolError(f"行情获取失败：{e}") from e
        if not q or not q.get("price"):
            raise ToolError(f"未查询到 {code} 的行情，请检查代码是否正确。")
        name = q.get("name", code)
        price = q.get("price")
        pct = q.get("pct", 0)
        return (f"[行情] {name}({code}) 最新价 {_fmt_number(price, 3)}，"
                f"当日涨跌 {pct:+.2f}%。")

    return Tool(name="quote", description="查实时行情（需 6 位股票代码）",
                extract=_extract, execute=_execute)


def _backtest_tool(runs_dir: str, norm) -> Tool:
    """查回测结果：读取 deploy/runs 下最近的回测记录。"""

    def _extract(raw: str) -> dict:
        m = _CODE_RE.search(raw)
        return {"code": m.group(1) if m else None}

    def _execute(code: str | None = None) -> str:
        root = Path(runs_dir)
        if not root.is_dir():
            raise ToolError("本机还没有回测记录，可先在前端跑一次回测。")
        records = []
        for run_path in sorted(root.iterdir()):
            if run_path.suffix != ".json":
                continue
            try:
                with run_path.open(encoding="utf-8") as fh:
                    r = json.load(fh)
            except Exception:
                continue
            if code and r.get("symbol") != norm(code):
                continue
            records.append(r)
        if not records:
            raise ToolError("没有找到匹配的回测结果" + (f"（{code}）" if code else "。"))
        records.sort(key=lambda r: r.get("created", 0), reverse=True)
        top = records[:5]
        lines = [f"[回测结果] 最近的 {len(top)} 次回测："]
        for r in top:
            m = r.get("metrics") or {}
            sym = r.get("symbol", "-")
            strat = r.get("strategy", r.get("strategy_type", "-"))
            ret = _fmt_number(m.get("total_return", 0), 2) + "%"
            mdd = _fmt_number(m.get("max_drawdown", 0), 2) + "%"
            sharpe = _fmt_number(m.get("sharpe", 0), 2)
            span = f"{r.get('start','')}~{r.get('end','')}"
            lines.append(f"- {sym} {strat} | 区间{span} | 总收益{ret} | 最大回撤{mdd} | Sharpe {sharpe} | 引擎 {r.get('engine_version','-')}")
        return "\n".join(lines)

    return Tool(name="backtest", description="查历史回测结果（可带股票代码过滤）",
                extract=_extract, execute=_execute)


def _radar_tool(sector_radar) -> Tool:
    """查板块雷达：返回当日板块 MRS 排名。"""

    def _extract(raw: str) -> dict:
        # 仅当出现显式分隔（板块：电力 / 行业：白酒）才按单板块查；
        # "板块雷达""看板块"等泛指不匹配，回退为当日全板块排名。
        m = re.search(r"(?:板块|行业|概念)\s*[:：]\s*([\u4e00-\u9fa5A-Za-z0-9]{1,8})", raw)
        return {"board_name": m.group(1) if m else None}

    def _execute(board_name: str | None = None) -> str:
        try:
            data = sector_radar.get_sector_radar(
                board_name=board_name, tab="all") if board_name else sector_radar.get_sector_radar(tab="all")
        except Exception as e:
            raise ToolError(f"板块雷达获取失败：{e}") from e
        if not data:
            raise ToolError("暂无板块雷达数据，请先运行 sector/refresh。")
        if data.get("error"):
            raise ToolError(str(data.get("error")))
        if board_name:
            b = data.get("board") or {}
            name = b.get("name", board_name)
            return (f"[板块雷达] {name} | 板块涨跌 {b.get('pct', 0):+.2f}% | MRS {b.get('mrs', 0):+.2f} "
                    f"({data.get('behavior','-')}) | 价量关系 {data.get('price_money_relation','-')} | "
                    f"趋势 {data.get('mrs_trend','-')} | 提示：MRS 为二次衍生指标，不代表主力真实意图。")
        items = data.get("items", [])[:10]
        if not items:
            raise ToolError("暂无板块雷达数据。")
        lines = [f"[板块雷达] {data.get('trade_date','')} 主力资金强度(MRS) 前 {len(items)} 名："]
        for i, it in enumerate(items, 1):
            lines.append(f"{i}. {it.get('name','-')} 涨跌 {it.get('pct',0):+.2f}% | MRS {it.get('mrs',0):+.2f} | 主力净流入 {it.get('main_inflow',0)/1e8:+.2f}亿")
        lines.append("提示：MRS 为二次衍生指标，不代表主力真实交易意图。")
        return "\n".join(lines)

    return Tool(name="sector_radar", description="查当日板块资金雷达（可指定板块名）",
                extract=_extract, execute=_execute)


def _attribution_tool(attribution_dir: str, runs_dir: str, norm) -> Tool:
    """查多因子归因：读 deploy/attribution/*/mfa_summary.json 摘要（可带代码过滤）。"""

    def _extract(raw: str) -> dict:
        m = _CODE_RE.search(raw)
        return {"code": m.group(1) if m else None}

    def _execute(code: str | None = None) -> str:
        root = Path(attribution_dir)
        if not root.is_dir():
            raise ToolError("本机还没有多因子归因结果，可先在前端跑一次带归因的回测。")
        recs = []
        for entry in sorted(root.iterdir()):
            sp = entry / "mfa_summary.json"
            if not sp.is_file():
                continue
            try:
                with sp.open(encoding="utf-8") as fh:
                    j = json.load(fh)
            except Exception:
                continue
            sym = None
            if runs_dir:
                try:
                    run_path = Path(runs_dir) / f"{entry.name}.json"
                    with run_path.open(encoding="utf-8") as fh:
                        sym = json.load(fh).get("symbol")
                except Exception:
                    pass
            if code and sym and sym != norm(code):
                continue
            recs.append((sp.stat().st_mtime, entry.name, j, sym))
        if not recs:
            raise ToolError("没有找到匹配的多因子归因结果" + (f"（{code}）" if code else "。"))
        recs.sort(key=lambda x: x[0], reverse=True)
        lines = [f"[多因子归因] 最近的 {len(recs[:5])} 次归因："]
        for _mtime, rid, j, sym in recs[:5]:
            s = j
            top = s.get("top_factors", [])
            tf = "、".join(f"{t.get('name')}({_fmt_number((t.get('pct') or 0) * 100, 1)}%)"
                           for t in top[:3]) or "-"
            hdr = f"- {rid}"
            if sym:
                hdr += f" {sym}"
            hdr += f" | 区间 {s.get('start_date','-')}~{s.get('end_date','-')}"
            hdr += f" | 累计alpha {_fmt_percent(s.get('cumulative_alpha', 0))}"
            hdr += f" | 覆盖度 {_fmt_number((s.get('coverage') or 0) * 100, 1)}%"
            lines.append(hdr)
            lines.append(f"    因子贡献: {tf}")
            interp = s.get("interpretation")
            if interp:
                lines.append(f"    {interp}")
        lines.append("覆盖度≈1 表示因子解释越充分；alpha 为超额收益（非投资建议）。")
        return "\n".join(lines)

    return Tool(name="factor_attribution", description="查多因子归因结果（可带股票代码）",
                extract=_extract, execute=_execute)


def _dashboard_tool(dashboard_dir: str) -> Tool:
    """查统一看板：列出 deploy/dashboard 下已生成的 HTML 看板文件。"""

    def _extract(raw: str) -> dict:
        del raw
        return {}

    def _execute() -> str:
        root = Path(dashboard_dir)
        if not root.is_dir():
            raise ToolError("本机还没有统一看板，可先在前端跑回测/归因/WF 后生成。")
        files = [path for path in root.iterdir() if path.suffix == ".html"]
        if not files:
            raise ToolError("还没有统一看板（deploy/dashboard 目录为空）。")
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        lines = [f"[统一看板] deploy/dashboard 下共 {len(files)} 个看板，最新 {len(files[:5])} 个："]
        for path in files[:5]:
            mtime = time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime)
            )
            lines.append(f"- {path.name}（生成于 {mtime}）")
        lines.append("提示：用浏览器打开对应 html 即可查看。")
        return "\n".join(lines)

    return Tool(name="unified_dashboard", description="列出已生成的多因子/回测统一看板",
                extract=_extract, execute=_execute)


# ── 装配 ─────────────────────────────────────────────────────────────────────

class Agent:
    """把三个只读工具与意图路由打包为一个可调用的 Agent 入口。"""

    def __init__(self, registry: ToolRegistry, router: IntentRouter):
        self._registry = registry
        self._router = router

    def route(self, msg: str) -> str | None:
        """返回命中的工具名；未命中返回 None。"""
        return self._router.route(msg)

    def run(self, tool_name: str, raw: str) -> str:
        tool = self._registry.get(tool_name)
        if not tool:
            return f"[工具 {tool_name}] 未注册"
        return tool.run(raw)

    def try_inject(self, msg: str) -> str | None:
        """意图路由 → 若命中工具则执行，返回注入文本；否则返回 None。

        chat() 据此把工具结果注入用户消息上下文，仍走 SSE 流式回答。
        """
        tool_name = self._router.route(msg)
        if not tool_name:
            return None
        try:
            return self.run(tool_name, msg)
        except Exception as e:
            # 兜底任何工具异常（含意外非 ToolError），保证绝不逃逸撕碎 SSE
            return f"[工具 {tool_name}] {e}"


def build_agent(core, sector_radar, runs_dir: str,
                attribution_dir: str | None = None,
                dashboard_dir: str | None = None) -> Agent:
    """装配 Agent：注册只读工具 + 路由规则。

    Args:
        core:           deploy/core 模块（提供 norm_code / tencent_quotes）
        sector_radar:   deploy/sector_radar 模块
        runs_dir:       deploy/runs 目录（回测结果存放处）
        attribution_dir: deploy/attribution 目录（缺省由 runs_dir 推导）
        dashboard_dir:   deploy/dashboard 目录（缺省由 runs_dir 推导）
    """
    base = Path(runs_dir).parent
    attribution_dir = attribution_dir or str(base / "attribution")
    dashboard_dir = dashboard_dir or str(base / "dashboard")

    registry = ToolRegistry()
    registry.register(_quote_tool(core))
    registry.register(_backtest_tool(runs_dir, core.norm_code))
    registry.register(_radar_tool(sector_radar))
    registry.register(_attribution_tool(attribution_dir, runs_dir, core.norm_code))
    registry.register(_dashboard_tool(dashboard_dir))

    router = IntentRouter()
    # 优先级：因子归因(最具体) > 回测 > 统一看板 > 板块雷达 > 行情
    router.add(RouteRule("factor_attribution",
                         keywords=("归因", "多因子", "因子贡献", "Carino", "alpha", "归因分析"),
                         priority=35))
    router.add(RouteRule("backtest",
                         keywords=("回测", "回测结果", "策略收益", "回测成绩"),
                         priority=30))
    router.add(RouteRule("unified_dashboard",
                         keywords=("统一看板", "看板", "综合看板", "总览看板", "dashboard"),
                         priority=25))
    router.add(RouteRule("sector_radar",
                         keywords=("板块", "行业", "概念", "雷达", "资金流向", "主力资金"),
                         priority=20))
    router.add(RouteRule("quote",
                         keywords=("行情", "股价", "现价", "报价", "价格", "多少", "涨了", "跌了", "涨跌"),
                         priority=10))
    return Agent(registry, router)
