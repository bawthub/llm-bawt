"""Which system user a turn runs as in the workspace.

One user per bridge session key (``bot:person``, plus ``:side`` or another scope). The
bridge runs one turn at a time per key, so two running turns never share a user, and the
kernel keeps one turn's login from another. A bot and person's keys share a group, which
is what lets a side chat work on the main chat's files.

There the bot goes by a name of its own, not its ID (:func:`workspace_key`), so its files
stay its own when it is renamed and never become another bot's (TASK-5002).

User numbers are never reused either: a deleted bot's files may go a little later.

A private session has a user, home and project folder apart from all of these, on no
volume. They are deleted when the session ends (TASK-3002).
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

#: Clear of the image's own users.
FIRST_ID = 20_000
#: The workspace's own volume. Both sides name a turn's home, so it is fixed here.
STATE = Path("/var/lib/bawt-workspace")
#: Project files, on the volume both sides have.
PROJECTS = Path("/workspace")
#: What people attach. The bridge owns it and nobody can list it: a turn is told the
#: full name of its own folder there, which can't be guessed.
SENT = PROJECTS / ".sent"
#: One folder per private session, named after its digest.
PRIVATE = Path("/run/bawt-private")
_PRIVATE_MARK = ":private:"


@dataclass(frozen=True)
class WorkspaceUser:
    uid: int
    gid: int


def pair_of(session_key: str) -> str:
    """The ``bot:person`` part of a session key. Refuses a key without both."""
    bot, _, rest = session_key.partition(":")
    person = rest.partition(":")[0]
    if not bot.strip() or not person.strip():
        raise ValueError(f"session key names no bot and person: {session_key!r}")
    return f"{bot}:{person}"


def workspace_key(session_key: str, name: str) -> str:
    """``session_key`` with the name of the bot's files in place of its ID."""
    pair_of(session_key)
    return f"{name}:{session_key.partition(':')[2]}"


def name_of(key: str) -> str:
    """The name in a :func:`workspace_key`."""
    return key.partition(":")[0]


def person_of(key: str) -> str:
    return pair_of(key).partition(":")[2]


def has_home(key: str) -> bool:
    """Whether a key on record has a home here. A chat's private sessions share a user,
    and each has a home of its own that goes when it ends."""
    return _PRIVATE_MARK not in key


def private_key(session_key: str, digest: str) -> str:
    """The key of a private session in the chat of ``session_key``."""
    return f"{session_key}{_PRIVATE_MARK}{digest}"


def private_digest(session_key: str) -> str | None:
    """Which private session a key names, or None for an ordinary one."""
    _, mark, digest = session_key.partition(_PRIVATE_MARK)
    if mark and not re.fullmatch(r"[0-9a-f]{32}", digest):
        raise ValueError(f"not a private session: {session_key!r}")
    return digest or None


def home_of(session_key: str, state: Path = STATE) -> Path:
    """The home of a key's user. No two keys share one, and none holds a ``/`` or ``:``.

    Nor a ``%``: ssh reads one in a home's name as a pattern and gives up.
    """
    pair_of(session_key)
    if digest := private_digest(session_key):
        return PRIVATE / digest / "home"
    return state / "homes" / quote(session_key, safe="").replace("%", "=")


def project_of(session_key: str, projects: Path = PROJECTS) -> Path:
    """The folder a bot and person's chats work in. Refuses a name that would leave it."""
    bot, _, person = pair_of(session_key).partition(":")
    for name in (bot, person):
        if "/" in name or name.startswith("."):
            raise ValueError(f"not a folder name: {name!r}")
    if digest := private_digest(session_key):
        return PRIVATE / digest / "project"
    return projects / bot / person


class WorkspaceUsers:
    """The numbers given out so far, kept in a file only root can write."""

    def __init__(self, path: Path) -> None:
        self._path = path
        # A damaged file must stop the supervisor: starting over would hand one
        # bot's files to another.
        saved = json.loads(path.read_text()) if path.exists() else {}
        self._uids: dict[str, int] = dict(saved.get("users", {}))
        self._gids: dict[str, int] = dict(saved.get("groups", {}))
        #: The deleted people whose homes are gone (``deleted_chats.person_mark``).
        self.forgotten: frozenset[str] = frozenset(saved.get("forgotten", ()))
        #: The highest number given out so far, which outlives the bot that had it.
        self._last: int = max(FIRST_ID - 1, saved.get("last", 0), *self._uids.values(), *self._gids.values())

    def get(self, session_key: str) -> WorkspaceUser:
        pair = pair_of(session_key)
        if private_digest(session_key):
            # A chat's private sessions run one at a time, so they take turns with one
            # user. It has no group in common with the chat, and no session is on record.
            session_key = pair = session_key.partition(_PRIVATE_MARK)[0] + _PRIVATE_MARK
        if session_key not in self._uids or pair not in self._gids:
            self._gids.setdefault(pair, self._next())
            self._uids.setdefault(session_key, self._next())
            self._save()
        return WorkspaceUser(self._uids[session_key], self._gids[pair])

    def of_bot(self, name: str) -> dict[str, int]:
        """One bot's keys and their users."""
        return {key: uid for key, uid in self._uids.items() if name_of(key) == name}

    def of_person(self, person: str) -> dict[str, int]:
        """One person's keys with every bot, and their users."""
        return {key: uid for key, uid in self._uids.items() if person_of(key) == person}

    def keys(self) -> list[str]:
        return list(self._uids)

    def drop(self, keys: Iterable[str]) -> None:
        """Forget these keys. Call it once their files are gone."""
        for key in keys:
            self._uids.pop(key, None)
        used = {pair_of(key) for key in self._uids} | set(self._uids)
        self._gids = {pair: gid for pair, gid in self._gids.items() if pair in used}
        self._save()

    def forgot(self, marks: Iterable[str]) -> None:
        """These people are done with, so whoever takes one's name later keeps their files."""
        self.forgotten |= set(marks)
        self._save()

    def _next(self) -> int:
        self._last += 1
        return self._last

    def _save(self) -> None:
        fresh = self._path.with_suffix(".new")
        with open(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
            json.dump({"users": self._uids, "groups": self._gids, "last": self._last,
                       "forgotten": sorted(self.forgotten)}, file)
            file.flush()
            os.fsync(file.fileno())
        fresh.replace(self._path)


def name_user(user: WorkspaceUser, session_key: str, home: Path, etc: Path = Path("/etc")) -> str:
    """List the user and its groups by name, which ``whoami``, git and ssh look for."""
    bot = re.sub(r"[^A-Za-z0-9_-]", "_", session_key.partition(":")[0])
    name = f"{bot}-{user.uid}"
    for file, line in (("group", f"{bot}-{user.gid}:x:{user.gid}:"), ("group", f"{name}:x:{user.uid}:"),
                       ("passwd", f"{name}:x:{user.uid}:{user.uid}::{home}:/bin/bash")):
        path = etc / file
        lines = path.read_text().splitlines()
        if line not in lines:
            # Private sessions share a user and each has its own home.
            kept = [other for other in lines if other.partition(":")[0] != line.partition(":")[0]]
            fresh = path.with_name(f"{file}.new")
            fresh.write_text("\n".join([*kept, line, ""]))
            fresh.chmod(0o644)
            fresh.replace(path)
    return name


__all__ = ["FIRST_ID", "PRIVATE", "SENT", "WorkspaceUser", "WorkspaceUsers", "has_home", "home_of", "name_of",
           "name_user", "pair_of", "person_of", "private_digest", "private_key", "project_of", "workspace_key"]
