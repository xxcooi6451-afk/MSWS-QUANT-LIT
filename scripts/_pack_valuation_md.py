"""Pack valuation module sources + scheme into one Desktop markdown file."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESK = Path.home() / "Desktop"
OUT = DESK / "企业量化估值模块_代码与方案汇总.md"

FILES = [
    ROOT / "docs/research/企业量化估值系统详细实施方案_V1.0.md",
    ROOT / "quant/valuation/__init__.py",
    ROOT / "quant/valuation/engine.py",
    ROOT / "quant/valuation/data_loader.py",
    ROOT / "quant/valuation/models.py",
    ROOT / "quant/valuation/ledger.py",
    ROOT / "quant/valuation/params.py",
    ROOT / "quant/valuation/report.py",
    ROOT / "quant/valuation/store.py",
    ROOT / "quant/valuation/providers.py",
    ROOT / "deploy/data/valuation/model_parameters.yaml",
    ROOT / "deploy/data/valuation/indicator_dictionary.yaml",
    ROOT / "deploy/frontend/js/valuation.js",
    ROOT / "tests/quant/valuation/test_engine_report.py",
    ROOT / "tests/quant/valuation/test_data_loader.py",
    ROOT / "tests/quant/valuation/test_models.py",
    ROOT / "tests/contracts/test_valuation_ui.py",
]

ROUTE_MARKERS = [
    ("deploy/http_post_routes.py", ["def valuation_run", "/api/valuation"]),
    ("deploy/http_get_routes.py", ["def _handle_valuation_get", "/api/valuation"]),
    ("deploy/http_metadata.py", ["/api/valuation"]),
    ("deploy/perf_budget.py", ["/api/valuation"]),
]

LANG = {
    ".py": "python",
    ".js": "javascript",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".html": "html",
    ".json": "json",
}


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for lo, hi in ranges:
        if merged and lo <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def extract_route_snippets() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for rel, markers in ROUTE_MARKERS:
        path = ROOT / rel
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        keep: list[tuple[int, int]] = []
        for i, line in enumerate(lines):
            if any(m in line for m in markers) or "valuation" in line.lower():
                keep.append((max(0, i - 2), min(len(lines), i + 25)))
        chunks = []
        for lo, hi in _merge_ranges(keep):
            body = "\n".join(f"{n + 1:>5}|{lines[n]}" for n in range(lo, hi))
            chunks.append(f"# lines {lo + 1}-{hi}\n{body}")
        if chunks:
            out.append((rel, "\n\n".join(chunks)))
    return out


def extract_app_html_snip() -> str:
    path = ROOT / "deploy/frontend/views/app.html"
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        hit = (
            "view-valuation" in lines[i]
            or 'data-view="valuation"' in lines[i]
            or "valuation.js" in lines[i]
        )
        if not hit:
            i += 1
            continue
        lo = max(0, i - 1)
        if "view-valuation" in lines[i]:
            hi = i + 1
            while hi < len(lines) and not (
                lines[hi].strip().startswith("<section") and hi > i + 5
            ):
                hi += 1
                if hi - i > 120:
                    break
        else:
            hi = min(len(lines), i + 3)
        blocks.append((lo, hi))
        i = hi
    parts = []
    for lo, hi in _merge_ranges(blocks):
        parts.append("\n".join(f"{n + 1:>5}|{lines[n]}" for n in range(lo, hi)))
    return "\n\n".join(parts)


def main() -> int:
    DESK.mkdir(parents=True, exist_ok=True)
    route_snippets = extract_route_snippets()
    app_snip = extract_app_html_snip()

    parts: list[str] = [
        "# 企业量化估值模块 · 代码与方案汇总",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 仓库根目录：`{ROOT}`",
        "- 说明：汇总估值模块核心源码、配置、前端、测试与方案文档，便于离线查阅。",
        "",
        "## 目录",
        "",
    ]
    parts.extend(
        f"- `{path.relative_to(ROOT).as_posix()}`"
        for path in FILES
        if path.is_file()
    )
    parts.append("- `deploy/frontend/views/app.html`（估值相关片段）")
    for rel, _ in route_snippets:
        parts.append(f"- `{rel}`（估值相关片段）")
    parts.extend(["", "---", ""])

    for path in FILES:
        rel = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            parts.extend([f"## 缺失：`{rel}`", ""])
            continue
        fence = LANG.get(path.suffix.lower(), "")
        text = path.read_text(encoding="utf-8", errors="replace")
        parts.extend(
            [
                f"## 文件：`{rel}`",
                "",
                f"- 字节：{path.stat().st_size}",
                "",
                f"```{fence}",
                text.rstrip() + "\n",
                "```",
                "",
                "---",
                "",
            ]
        )

    if app_snip:
        parts.extend(
            [
                "## 文件片段：`deploy/frontend/views/app.html`（估值相关）",
                "",
                "```html",
                app_snip,
                "```",
                "",
                "---",
                "",
            ]
        )

    for rel, chunk in route_snippets:
        parts.extend(
            [
                f"## 文件片段：`{rel}`（估值相关）",
                "",
                "```python",
                chunk,
                "```",
                "",
                "---",
                "",
            ]
        )

    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"size_mb {OUT.stat().st_size / 1024 / 1024:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
