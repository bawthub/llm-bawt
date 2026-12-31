"""The bridge's own copies of the sessions that run in the workspace.

A workspace session's file belongs to that chat's user over there, and the bridge never
opens it. The CLI also reports each line it writes, and those are kept here, in a folder
of their own: a session started with computer access on can't resume one of these.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from agent_bridge.bot_workspace.users import PROJECTS, name_of
from agent_bridge.private_home import claude_transcripts
from claude_agent_sdk.types import SessionKey, SessionStore, SessionStoreEntry

#: The suffix of the file beside a session with the name of the bot it belongs to.
_OWNER = ".owner"
#: The one with its thinking-token counts (:mod:`.reasoning_ledger`).
REASONING = ".reasoning.json"
_FOLDER_NAME = re.compile(r"[A-Za-z0-9._-]{1,255}")
#: Held to write a copy and to delete copies, so none is written after its bot's are deleted.
_copies = threading.Lock()
_deleted: frozenset[str] = frozenset()


class BotDeleted(RuntimeError):
    """The bot these copies belong to was deleted."""


def project_folder(cwd: Path | str) -> str:
    """The name the CLI gives the folder with a working directory's sessions."""
    return re.sub(r"[^a-zA-Z0-9]", "-", str(cwd))


def folder() -> Path:
    return Path.home() / ".claude" / "workspace-projects"


def find(session_id: str) -> Path | None:
    """The copy of ``session_id``, if it runs in the workspace."""
    if not _FOLDER_NAME.fullmatch(session_id):
        return None
    return next(iter([*folder().glob(f"*/{session_id}.jsonl"), *claude_transcripts(session_id)]), None)


@contextmanager
def writing(key: str, session: Path) -> Iterator[None]:
    """Hold this to write a copy of ``key``'s ``session``: its file's path without the suffix."""
    with _copies:
        if name_of(key) in _deleted:
            raise BotDeleted(name_of(key))
        session.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Its first lines don't say whose it is, and other bots' can be in the same folder.
        if not (owner := _file(session, _OWNER)).exists():
            owner.write_text(name_of(key), encoding="utf-8")
        yield


def _file(session: Path, suffix: str) -> Path:
    return session.with_name(session.name + suffix)


def forget_bots(names: frozenset[str]) -> None:
    """Delete the copies of these bots' sessions, and take no more of them."""
    global _deleted
    with _copies:
        _deleted = names
        for name in names:
            for copies in folder().glob(f"{project_folder(PROJECTS / name)}-*"):
                # A session is its owner, a file, a folder of its subagents, or some of these.
                for session in {path.with_name(re.sub(r"\.(jsonl|owner)$", "", path.name))
                                for path in copies.iterdir()}:
                    # "a" with person "b-c" and "a-b" with "c" have one folder.
                    if _bot_of(session) == name:
                        _file(session, ".jsonl").unlink(missing_ok=True)
                        if session.exists():
                            shutil.rmtree(session)
                        _file(session, REASONING).unlink(missing_ok=True)
                        _file(session, _OWNER).unlink(missing_ok=True)
                if not any(copies.iterdir()):
                    copies.rmdir()


def _bot_of(session: Path) -> str | None:
    """Whose session this is, or None if nothing says."""
    if (owner := _file(session, _OWNER)).exists():
        return owner.read_text(encoding="utf-8")
    # v0.1.232 wrote no owner: go by the folder it began in.
    for path in (_file(session, ".jsonl"), *session.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
            with suppress(ValueError):  # half a line, or a folder outside
                if cwd := json.loads(line).get("cwd"):
                    return Path(cwd).relative_to(PROJECTS).parts[0]
    return None


def _place(root: Path, key: SessionKey) -> Path:
    # The names come from a program a bot controls.
    parts = [key["project_key"], key["session_id"], *key.get("subpath", "").split("/")]
    parts = parts if key.get("subpath") else parts[:2]
    if any(not _FOLDER_NAME.fullmatch(part) or part in (".", "..") for part in parts):
        raise ValueError("not a session's name")
    return root.joinpath(*parts[:-1], f"{parts[-1]}.jsonl")


class WorkspaceSessions(SessionStore):
    """What the SDK hands each reported line to. A private session's go in its own home."""

    def __init__(self, key: str, private_home: Path | None = None) -> None:
        self._key = key
        self._root = private_home / "projects" if private_home else folder()

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        with suppress(BotDeleted):
            path = _place(self._root, key)
            await asyncio.to_thread(self._append, self._root / key["project_key"] / key["session_id"], path, entries)

    def _append(self, session: Path, path: Path, entries: list[SessionStoreEntry]) -> None:
        with writing(self._key, session):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.writelines(json.dumps(entry, separators=(",", ":")) + "\n" for entry in entries)

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        """Nothing: the workspace resumes from its own file."""
        return None


__all__ = ["WorkspaceSessions", "find", "folder", "forget_bots", "project_folder", "writing"]
