"""P0-3 / P4-B：dashboard 门禁 exit 码与弱密钥拒绝。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_dashboard_ready.py"


def _load_main():
    ns: dict = {}
    code = compile(SCRIPT.read_text(encoding="utf-8"), str(SCRIPT), "exec")
    exec(code, ns)
    return ns["main"]


def test_check_dashboard_ready_missing_deps(monkeypatch, capsys):
    import importlib.util as iu

    real_find = iu.find_spec

    def _fake(name, *a, **k):
        if name in ("fastapi", "uvicorn"):
            return None
        return real_find(name, *a, **k)

    monkeypatch.setattr(iu, "find_spec", _fake)
    monkeypatch.setenv("SECRET_KEY", "a" * 32)
    rc = _load_main()()
    err = capsys.readouterr().err
    assert rc == 2
    assert "fastapi" in err
    assert "prod_start" in err


def test_check_dashboard_ready_rejects_weak_secret(monkeypatch, capsys):
    import importlib.util as iu
    from types import SimpleNamespace

    monkeypatch.setattr(
        iu,
        "find_spec",
        lambda name, *_a, **_k: (
            SimpleNamespace(name=name)
            if name in ("fastapi", "uvicorn")
            else iu.find_spec(name)
        ),
    )
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("VIBE_DASHBOARD_SECRET_KEY", raising=False)
    rc = _load_main()()
    err = capsys.readouterr().err
    assert rc == 2
    assert "密钥" in err or "SECRET" in err


def test_check_dashboard_ready_rejects_change_me(monkeypatch, capsys):
    import importlib.util as iu
    from types import SimpleNamespace

    monkeypatch.setattr(
        iu,
        "find_spec",
        lambda name, *_a, **_k: (
            SimpleNamespace(name=name) if name in ("fastapi", "uvicorn") else None
        ),
    )
    monkeypatch.setenv("SECRET_KEY", "change-me-in-production")
    rc = _load_main()()
    assert rc == 2
    assert "弱密钥" in capsys.readouterr().err


def test_check_dashboard_ready_ok_when_present(monkeypatch, capsys):
    import importlib.util as iu
    from types import SimpleNamespace

    monkeypatch.setattr(
        iu,
        "find_spec",
        lambda name, *_a, **_k: (
            SimpleNamespace(name=name) if name in ("fastapi", "uvicorn") else None
        ),
    )
    monkeypatch.setenv("SECRET_KEY", "k" * 32)
    rc = _load_main()()
    out = capsys.readouterr().out
    assert rc == 0
    assert "OK" in out
    assert "实验" in out


def test_experimental_marker_exists():
    assert (ROOT / "dashboard" / "EXPERIMENTAL.md").is_file()
    text = (ROOT / "dashboard" / "EXPERIMENTAL.md").read_text(encoding="utf-8")
    assert "P4-B" in text
    assert "8899" in text
