"""Regression tests for TASK-2215 route audit fixes."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from llm_bawt.service.routes import sessions


# --- session PATCH validates every field before mutating -----------------

class _FakeStorage:
    def __init__(self):
        self.calls: list[tuple] = []
        self.sessions = self

    async def set_session_status(self, session_id, status, bot_id=None):
        self.calls.append(("status", status))
        return True

    async def update_session_metadata(self, session_id, meta, bot_id=None):
        self.calls.append(("meta", meta))


def test_session_patch_with_blank_title_does_not_commit_status(monkeypatch):
    storage = _FakeStorage()

    async def owned(*args, **kwargs):
        return {"id": "s1", "status": "archived"}

    monkeypatch.setattr(sessions, "get_effective_bot_id", lambda bot_id=None: "nova")
    monkeypatch.setattr(sessions, "_resolve_user", lambda user: "operator")
    monkeypatch.setattr(sessions, "_owned_session_or_404", owned)
    monkeypatch.setattr(sessions, "get_storage", lambda: storage)

    body = sessions.UpdateSessionRequest(status="deleted", title="   ")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(sessions.update_session("s1", body, bot_id=None, user=None))
    assert exc.value.status_code == 422
    assert storage.calls == []
