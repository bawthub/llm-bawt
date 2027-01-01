"""Which chats' transcripts a bridge is to delete (TASK-4766).

A harness keeps its own transcript of every chat, under its own session id. When a
person deletes their account the app adds their ids to the Redis set :data:`KEY` and
says so with :data:`ACTION` on every bridge's stream. Each bridge also looks when it
starts, so one that was off catches up. Ids are never reused, so the set can't name a
chat that still exists; a person's name could, once somebody new takes it.
"""
from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

KEY = "agent:chats:gone"
#: The app's command, for every bridge whatever its harness: the set changed.
ACTION = "chats.gone"
#: The Claude bridge's copy for the workspace, next to the link's secret.
FILE = "gone-chats"
RETRY_SECONDS = 30.0
_ID_LENGTH = 36


def claude_files(projects: Path) -> Iterable[tuple[str, Path]]:
    """``(session id, file or folder)`` for what Claude keeps of each chat under ``projects``."""
    return ((path.name[:_ID_LENGTH], path) for path in projects.glob("*/*"))


def codex_files(home: Path) -> Iterable[tuple[str, Path]]:
    return ((path.stem[-_ID_LENGTH:], path) for path in home.rglob("rollout-*.jsonl"))


def delete(files: Iterable[tuple[str, Path]], ids: frozenset[str]) -> int:
    """Delete the files of these chats; how many there were."""
    found = [path for session, path in files if session in ids]
    for path in found:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    return len(found)


__all__ = ["ACTION", "FILE", "KEY", "RETRY_SECONDS", "claude_files", "codex_files", "delete"]
