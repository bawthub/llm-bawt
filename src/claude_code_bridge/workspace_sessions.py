"""The bridge's own copies of the sessions that run in the workspace.

A workspace session's file belongs to that chat's user over there, and the bridge never
opens it. The CLI also reports each line it writes, and those are kept here, in a folder
of their own: a session started with computer access on can't resume one of these.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from claude_agent_sdk.types import SessionKey, SessionStore, SessionStoreEntry

_FOLDER_NAME = re.compile(r"[A-Za-z0-9._-]{1,255}")


def project_folder(cwd: Path | str) -> str:
    """The name the CLI gives the folder with a working directory's sessions."""
    return re.sub(r"[^a-zA-Z0-9]", "-", str(cwd))


def folder() -> Path:
    return Path.home() / ".claude" / "workspace-projects"


def find(session_id: str) -> Path | None:
    """The copy of ``session_id``, if it runs in the workspace."""
    if not _FOLDER_NAME.fullmatch(session_id):
        return None
    return next(iter(folder().glob(f"*/{session_id}.jsonl")), None)


def _place(key: SessionKey) -> Path:
    # The names come from a program a bot controls.
    parts = [key["project_key"], key["session_id"], *key.get("subpath", "").split("/")]
    parts = parts if key.get("subpath") else parts[:2]
    if any(not _FOLDER_NAME.fullmatch(part) or part in (".", "..") for part in parts):
        raise ValueError("not a session's name")
    return folder().joinpath(*parts[:-1], f"{parts[-1]}.jsonl")


class WorkspaceSessions(SessionStore):
    """What the SDK hands each reported line to."""

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        await asyncio.to_thread(self._append, _place(key), entries)

    @staticmethod
    def _append(path: Path, entries: list[SessionStoreEntry]) -> None:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.writelines(json.dumps(entry, separators=(",", ":")) + "\n" for entry in entries)

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        """Nothing: the workspace resumes from its own file."""
        return None


__all__ = ["WorkspaceSessions", "find", "folder", "project_folder"]
