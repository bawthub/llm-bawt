"""Which chats' transcripts a bridge is to delete (TASK-4766).

A harness keeps its own transcript of every chat, under its own session id. When a
person deletes their account the app adds their ids to the Redis set :data:`KEY` and
says so with :data:`ACTION` on the mansion's stream. Each mansion bridge also looks when
it starts, so one that was off catches up; houses share its files and leave it to do
this. It adds the ids to :func:`deleted_key` once their files are gone, which the app
waits for. Ids are never reused, so the set can't name a chat that still exists.

A harness drops old transcripts by itself, so the ids don't find every home a person has
in the workspace. The set also names the person, by :func:`person_mark`: a hash no one can
read a name from, made once for each deletion. The workspace acts on each one once, before
the app lets go of the name, so a new person who takes it loses nothing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import shutil
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from itertools import chain
from pathlib import Path

logger = logging.getLogger(__name__)

KEY = "agent:chats:gone"
#: The app's command, for every bridge whatever its harness: the set changed.
ACTION = "chats.gone"
#: The Claude bridge's copy for the workspace, next to the link's secret.
FILE = "gone-chats"
#: How a :func:`person_mark` starts.
PERSON = "person:"
#: The harnesses that keep transcripts.
HARNESSES = ("claude-code", "codex")
#: The one whose bridge speaks for the workspace, where the others' bots have homes too.
WORKSPACE_HARNESS = "claude-code"
RETRY_SECONDS = 30.0
#: How often a bridge asks whether the workspace has deleted its own copies.
ASK_SECONDS = 2.0
_ID_LENGTH = 36
#: How long to wait for a Codex that is writing to one of its databases.
_SQLITE_WAIT_SECONDS = 30


def deleted_key(harness: str) -> str:
    """The Redis set of the chats whose transcripts this harness's bridge has deleted."""
    return f"agent:chats:deleted:{harness}"


def person_mark(person: str) -> str:
    """Names a person who is deleting their account, to somebody who knows the name."""
    return _mark(secrets.token_hex(16), person)


def marks(mark: str, person: str) -> bool:
    """Whether this entry of the set is a :func:`person_mark` of theirs."""
    return mark.startswith(PERSON) and mark == _mark(mark.split(":")[1], person)


def _mark(salt: str, person: str) -> str:
    return f"{PERSON}{salt}:{hashlib.sha256(f'{salt}:{person}'.encode()).hexdigest()}"


def digest(ids: Iterable[str]) -> str:
    """A list of chats, short enough to repeat."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def claude_files(projects: Path) -> Iterable[tuple[str, Path]]:
    """``(session id, file or folder)`` for what Claude keeps of each chat under ``projects``."""
    return ((path.name[:_ID_LENGTH], path) for path in projects.glob("*/*"))


def claude_home_files(home: Path) -> Iterable[tuple[str, Path]]:
    """The same for a whole ``.claude``: edited files, notes and logs are in folders beside ``projects``."""
    return chain(claude_files(home / "projects"), claude_files(home))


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


def delete_codex_rows(home: Path, ids: frozenset[str]) -> int:
    """Delete these chats from Codex's own databases, which repeat what was said; how many rows.

    Its tables change between versions, so this goes by any text column that holds a chat's id.
    """
    deleted = 0
    for path in home.glob("*.sqlite"):
        with closing(sqlite3.connect(path, timeout=_SQLITE_WAIT_SECONDS)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")
            with db:
                db.execute("BEGIN")
                db.execute("PRAGMA defer_foreign_keys = ON")  # tables come in no order
                before = db.total_changes
                for table, column in db.execute(
                        "SELECT t.name, c.name FROM sqlite_master t, pragma_table_info(t.name) c "
                        "WHERE t.type = 'table' AND t.name NOT LIKE 'sqlite_%' AND upper(c.type) = 'TEXT'").fetchall():
                    db.execute(f'DELETE FROM "{table}" WHERE "{column}" IN (SELECT value FROM json_each(?))',
                               (json.dumps(sorted(ids)),))
                count = db.total_changes - before
            if count:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                deleted += count
    return deleted


__all__ = ["ACTION", "ASK_SECONDS", "FILE", "HARNESSES", "KEY", "PERSON", "RETRY_SECONDS", "WORKSPACE_HARNESS", "claude_files", "claude_home_files",
           "codex_files", "delete", "delete_codex_rows", "deleted_key", "digest", "marks", "person_mark"]
