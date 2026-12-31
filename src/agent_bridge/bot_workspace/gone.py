"""Which bots' files in the workspace are to be deleted (TASK-5002).

A bot's place there goes by a name the app gives it, never by its ID: a renamed bot
keeps the name, and a deleted one's is never given to another. So a list of the deleted
names can't point at a bot that still exists, however late it is or whatever backup the
database came from.

The app keeps the list in Redis under :data:`KEY` and says so with :data:`ACTION`. The
bridge keeps a copy next to the link's secret, where it waits for a workspace that is
offline.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

#: The app's command, on the commands stream: the list changed.
ACTION = "workspace.gone"
KEY = "agent:workspace:gone"
FILE = "gone"


def dump(names: Iterable[str]) -> str:
    return json.dumps(sorted(names))


def load(saved: str) -> frozenset[str]:
    return frozenset(json.loads(saved))


def read(path: Path) -> frozenset[str]:
    """The names in the bridge's copy; none when no list came yet."""
    try:
        return load(path.read_text())
    except FileNotFoundError:
        return frozenset()


def keep(names: Iterable[str], path: Path) -> None:
    fresh = path.with_suffix(".new")
    fresh.write_text(dump(names))
    fresh.replace(path)


__all__ = ["ACTION", "FILE", "KEY", "dump", "keep", "load", "read"]
