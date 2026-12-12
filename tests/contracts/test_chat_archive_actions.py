"""Behavior contracts for the chat archive POST action."""

from __future__ import annotations

import json
from pathlib import Path

from deploy.http_post_routes import PostRouteMixin


class _ArchiveRuntime:
    def __init__(self, archive_dir: Path):
        self.ARCH_D = str(archive_dir)

    def _jd(self, path: str, default: object) -> object:
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return default

    def _js(self, path: str, payload: object) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)


class _FakeHandler(PostRouteMixin):
    def __init__(self, archive_dir: Path):
        self.app = _ArchiveRuntime(archive_dir)
        self.response: tuple[dict, int] | None = None

    def _runtime(self) -> _ArchiveRuntime:
        return self.app

    def _json(self, obj: dict, code: int = 200) -> None:
        self.response = (obj, code)

    def _err(self, code: int, message: str = "not found") -> None:
        self.response = ({"error": message}, code)


def _write_archive(root: Path, date: str, chats: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{date}.json").write_text(
        json.dumps({"date": date, "chats": chats}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_list_summarizes_archive_days(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(archive, "2026-10-01", [
        {"title": "first", "messages": [{"role": "user", "content": "a"}]},
    ])
    _write_archive(archive, "2026-10-02", [
        {"title": "second", "messages": [{"role": "user", "content": "b"}]},
        {"title": "third", "messages": []},
    ])

    handler = _FakeHandler(archive)
    handler.chat_archive({})

    assert handler.response == ({
        "days": [
            {"date": "2026-10-02", "chats": 2, "messages": 1},
            {"date": "2026-10-01", "chats": 1, "messages": 1},
        ]
    }, 200)


def test_day_and_delete_use_sanitized_existing_paths(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(archive, "2026-10-01", [
        {"title": "chat", "messages": [{"role": "user", "content": "hello"}]}
    ])
    handler = _FakeHandler(archive)

    handler.chat_archive({"action": "day", "date": "2026-10-01"})
    assert handler.response == ({"date": "2026-10-01", "chats": [
        {"title": "chat", "messages": [{"role": "user", "content": "hello"}]}
    ]}, 200)

    handler.chat_archive({"action": "day", "date": "../../2026-10-01"})
    assert handler.response[1] == 200
    assert handler.response[0]["date"] == "2026-10-01"

    handler.chat_archive({"action": "day", "date": "../../2026-99-01"})
    assert handler.response == ({"error": "该日期没有存档"}, 404)

    handler.chat_archive({"action": "delete", "date": "2026-10-01"})
    assert handler.response == ({"ok": True}, 200)
    assert not (archive / "2026-10-01.json").exists()

    handler.chat_archive({"action": "delete", "date": "2026-10-01"})
    assert handler.response == ({"error": "该日期没有存档"}, 404)


def test_search_locks_title_and_message_semantics(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(archive, "2026-10-01", [
        {
            "title": "Alpha strategy",
            "messages": [
                {"role": "user", "time": "09:00", "content": "please find alpha"},
            ],
        },
        {
            "title": "Other chat",
            "messages": [
                {"role": "assistant", "time": "10:00", "content": "ALPHA found here"},
            ],
        },
    ])
    handler = _FakeHandler(archive)

    handler.chat_archive({"action": "search", "q": "  "})
    assert handler.response == ({"q": "", "results": []}, 200)

    handler.chat_archive({"action": "search", "q": "alpha"})
    payload = handler.response[0]
    assert payload["q"] == "alpha"
    assert payload["results"][0] == {
        "date": "2026-10-01",
        "title": "Alpha strategy",
        "role": "",
        "time": "",
        "snippet": "命中会话标题，共 1 条消息",
    }
    assert payload["results"][1] == {
        "date": "2026-10-01",
        "title": "Alpha strategy",
        "role": "user",
        "time": "09:00",
        "snippet": "please find alpha",
    }

    handler.chat_archive({"action": "search", "q": "alpha", "scope": "title"})
    assert len(handler.response[0]["results"]) == 1


def test_search_caps_results_at_100(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(archive, "2026-10-01", [
        {
            "title": f"chat {index}",
            "messages": [{"role": "user", "content": f"needle {index}"}],
        }
        for index in range(150)
    ])
    handler = _FakeHandler(archive)

    handler.chat_archive({"action": "search", "q": "needle"})

    assert len(handler.response[0]["results"]) == 100


def test_save_groups_valid_messages_and_normalizes_dates(tmp_path, monkeypatch):
    from deploy import http_post_routes

    monkeypatch.setattr(http_post_routes.time, "strftime", lambda _: "2026-10-05")
    archive = tmp_path / "archive"
    handler = _FakeHandler(archive)
    long_content = "x" * 4010

    handler.chat_archive({
        "action": "save",
        "chats": [
            {
                "title": "valid chat",
                "messages": [
                    {"role": "user", "date": "2026-10-01", "time": "09:00", "content": long_content},
                    {"role": "assistant", "date": "bad-date", "time": "09:01", "content": "grouped"},
                    {"role": "system", "date": "2026-10-01", "content": "ignored"},
                    {"role": "user", "date": "2026-10-01", "content": ""},
                ],
            },
            {"title": "missing messages"},
            {"messages": "not-a-list"},
        ],
    })

    assert handler.response == ({"ok": True, "days": ["2026-10-01", "2026-10-05"]}, 200)
    first = json.loads((archive / "2026-10-01.json").read_text(encoding="utf-8"))
    assert first["chats"][0]["messages"][0]["content"] == "x" * 4000
    fallback = json.loads((archive / "2026-10-05.json").read_text(encoding="utf-8"))
    assert fallback["chats"][0]["messages"] == [
        {"role": "assistant", "content": "grouped", "time": "09:01"}
    ]


def test_unknown_action_returns_400(tmp_path):
    handler = _FakeHandler(tmp_path / "archive")
    handler.chat_archive({"action": "unexpected"})
    assert handler.response == ({"error": "未知操作"}, 400)
