"""Which MCP tools a bot has ready from the start of every turn (TASK-4143).

ready = the default for the bot's kind + every one of its tags' lists
        + the bot's own picks - the tools switched off for that bot

* ``mcp_always_loaded_tools`` (global) holds the shared lists: ``chat`` and
  ``default`` are the defaults for chat and Claude Code bots, any other key is
  a tag's list. A Claude Code turn on a local model gets ``local_model``
  instead of the default and tag lists: it reads every definition slowly.
* ``own_ready_tools`` (per bot) holds ``{"add": [...], "off": [...]}``.

A name is a BawtHub tool (``tasks_board``) or a connected MCP server's tool
(``<slug>__<tool>``). Ready is not allowed: grants, approvals and switched-off
settings still decide what a call may do, and a name nothing offers is ignored.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

SHARED_KEY = "mcp_always_loaded_tools"
OWN_KEY = "own_ready_tools"
#: Listed only while they can be used, and then ready for every bot that has them (TASK-5194).
READY_WHILE_LISTED = frozenset({"vrchat"})
CHAT, CLAUDE, LOCAL_MODEL = "chat", "default", "local_model"  # keys in the shared lists
RESERVED = frozenset({CHAT, CLAUDE, LOCAL_MODEL})
FROM_DEFAULT, FROM_BOT, FROM_TAG = "default", "bot", "tag:"
MAX_READY = 30  # per bot, on the combined list
MAX_NAME_LENGTH = 200


def names(value: Any) -> list[str]:
    """The usable names in a stored list, in order and once each."""
    return list(dict.fromkeys(n for n in value if isinstance(n, str) and n)) if isinstance(value, list) else []


def shared_list(shared: Any, key: str) -> list[str]:
    """One shared list: the saved one, else the shipped one."""
    if isinstance(shared, dict) and key in shared:
        return names(shared[key])
    from ..setting_definitions import SETTING_DEFINITIONS

    return names(SETTING_DEFINITIONS[SHARED_KEY].default.get(key))


def tag_lists(shared: Any) -> dict[str, list[str]]:
    """Every tag's list that has a tool."""
    if not isinstance(shared, dict):
        return {}
    return {tag: found for tag, value in sorted(shared.items()) if tag not in RESERVED and (found := names(value))}


def own_lists(own: Any) -> tuple[list[str], list[str]]:
    """A bot's picks and its switched-off tools."""
    own = own if isinstance(own, dict) else {}
    return names(own.get("add")), names(own.get("off"))


@dataclass(frozen=True)
class ReadyTools:
    """One bot's combined list. Names are sorted, so its tool list stays the same between turns."""

    #: Every listed tool and where it comes from: "default", "tag:<slug>", "bot".
    sources: dict[str, tuple[str, ...]]
    off: frozenset[str]
    tools: tuple[str, ...]
    #: Listed and on, but over the limit.
    left_out: tuple[str, ...]

    @property
    def wanted(self) -> int:
        return len(self.tools) + len(self.left_out)


def combine(shared: Any, own: Any = None, tags: Iterable[str] | None = (), *, chat: bool = False,
            local_model: bool = False) -> ReadyTools:
    """The bot's ready tools. Over the limit, its own picks stay first, then tags, then the default."""
    picks, off = own_lists(own)
    groups: list[tuple[str, list[str]]] = [(FROM_BOT, picks)]
    if local_model:
        groups.append((FROM_DEFAULT, shared_list(shared, LOCAL_MODEL)))
    else:
        lists = tag_lists(shared)
        groups += [(FROM_TAG + tag, lists[tag]) for tag in sorted(set(tags or ()) & lists.keys())]
        groups.append((FROM_DEFAULT, shared_list(shared, CHAT if chat else CLAUDE)))
    sources: dict[str, tuple[str, ...]] = {}
    for source, listed in groups:
        for name in sorted(listed):
            sources[name] = (*sources.get(name, ()), source)
    wanted = [n for n in sources if n not in off]
    return ReadyTools(
        sources=dict(sorted(sources.items())), off=frozenset(off) & sources.keys(),
        tools=tuple(sorted(wanted[:MAX_READY])), left_out=tuple(sorted(wanted[MAX_READY:])))


def check_write(key: str, value: Any) -> str | None:
    """Why ``value`` can't be saved under ``key``, or None."""
    def ok(listed: Any) -> bool:
        return isinstance(listed, list) and all(
            isinstance(n, str) and 0 < len(n.strip()) == len(n) <= MAX_NAME_LENGTH for n in listed)

    if not isinstance(value, dict) or not all(ok(listed) for listed in value.values()):
        return "Ready tools must be lists of tool names"
    if key == OWN_KEY and not value.keys() <= {"add", "off"}:
        return "A bot's own ready tools take only 'add' and 'off'"
    return None


def lock(conn: Any) -> None:
    """One writer of ready tools at a time, until ``conn``'s transaction ends."""
    from sqlalchemy import text

    if conn.dialect.name == "postgresql":
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": SHARED_KEY})


def move_tag_list(conn: Any, old: str, new: str | None) -> None:
    """Keep a renamed tag's list, or drop a deleted tag's, in the caller's transaction."""
    from sqlalchemy import text

    lock(conn)
    where = "WHERE scope_type = 'global' AND scope_id = '*' AND key = :key"
    raw = conn.execute(text(f"SELECT value_json FROM runtime_settings {where}"), {"key": SHARED_KEY}).scalar()
    shared = json.loads(raw) if raw else None
    if not isinstance(shared, dict) or old in RESERVED or old not in shared:
        return
    listed = shared.pop(old)
    if new is not None and new not in RESERVED:
        shared[new] = listed
    conn.execute(text(f"UPDATE runtime_settings SET value_json = :value, updated_at = now() {where}"),
                 {"key": SHARED_KEY, "value": json.dumps(shared, ensure_ascii=False)})
