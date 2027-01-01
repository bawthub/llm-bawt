"""What a person leaves outside the database: bridge transcripts and live streams.

The ids of their chats and runs are on rows, so they are parked in Redis before those
rows are committed away, and deleted after. A rollback leaves it all alone; a failure in
between is picked up by the next try. A transcript is on a disk only its bridge can
reach, so the bridge says when it is gone, and until then this isn't finished.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from typing import Any

from sqlalchemy import text

from agent_bridge.consumer_liveness import BACKEND_LABELS
from agent_bridge.deleted_chats import ACTION, HARNESSES, KEY, PERSON, WORKSPACE_HARNESS, deleted_key, person_mark
from agent_bridge.houses import HOUSE_STREAM_PREFIX, commands_stream
from agent_bridge.publisher import RUN_STREAM_PREFIX, SYSTEM_EVENTS_PREFIX, UNIFIED_EVENTS_PREFIX, USER_ROWS_PREFIX
from agent_bridge.user_scope import session_user
from agent_bridge.versions import mansion_versions_key

from ..sessions.agent_keys import KEYS_BEFORE

_PARKED = "agent:chats:erasing:"
#: How long the bridges get to say the transcripts are gone.
WAIT_SECONDS = 30.0
_PAGE = 500


class BridgeSilent(RuntimeError):
    """A bridge hasn't said that it deleted the transcripts."""


def find(conn, user: str) -> list[str]:
    """Every transcript (``chat:<harness>:<id>``) and bridge run (``run:<id>``) of theirs.

    With them goes their own mark, for the workspace homes they had: a home can outlive, or
    never have had, a chat whose id was saved."""
    chats = conn.execute(text("""
        WITH mine AS (SELECT CAST(session_metadata AS jsonb) AS m FROM sessions WHERE user_id = :user),
        ids AS (
            SELECT replace(e.key, '_', '-') AS harness, e.value AS id FROM mine, LATERAL jsonb_each_text(
                CASE WHEN jsonb_typeof(m->'agent_session_keys') = 'object' THEN m->'agent_session_keys'
                     ELSE '{}'::jsonb END) e
            -- A released one no longer says whose it is.
            UNION SELECT '', m->'agent_session_released'->>'key' FROM mine
            UNION SELECT '', before FROM mine, LATERAL jsonb_array_elements_text(
                CASE WHEN jsonb_typeof(m->CAST(:before AS text)) = 'array' THEN m->CAST(:before AS text) ELSE '[]'::jsonb END) before)
        SELECT harness, id FROM ids WHERE id ~ '^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$'
        """), {"user": user, "before": KEYS_BEFORE}).all()
    # No run stream is kept longer than seven days.
    runs = conn.execute(text("SELECT agent_request_id FROM turn_logs WHERE user_id = :user "
                             "AND agent_request_id IS NOT NULL AND created_at >= now() - interval '8 days'"),
                        {"user": user}).scalars()
    return [person_mark(user), *(f"chat:{harness}:{chat}" for harness, chat in chats), *(f"run:{run}" for run in runs)]


def park(client: Any, user: str, found: list[str]) -> None:
    if client is not None and found:
        client.sadd(_PARKED + user, *found)


def delete(client: Any, user: str) -> None:
    """After the commit: drop their live streams, and have the bridges delete the transcripts."""
    if client is None:
        return
    parked = [entry.partition(":")[::2] for entry in client.smembers(_PARKED + user)]
    streams = [SYSTEM_EVENTS_PREFIX + user, USER_ROWS_PREFIX + user]
    streams += [key for key in map(str, client.scan_iter(match=f"{UNIFIED_EVENTS_PREFIX}*", count=_PAGE))
                if key.removeprefix(UNIFIED_EVENTS_PREFIX).partition(":")[2] == user]
    streams += [RUN_STREAM_PREFIX + run for kind, run in parked if kind == "run"]
    for start in range(0, len(streams), _PAGE):
        client.delete(*streams[start:start + _PAGE])
    _delete_commands(client, user)
    chats = [rest.partition(":")[::2] for kind, rest in parked if kind == "chat"]
    marks = {f"{PERSON}{rest}" for kind, rest in parked if f"{kind}:" == PERSON}
    _delete_transcripts(client, chats, marks)
    client.delete(_PARKED + user)


def _delete_commands(client: Any, user: str) -> None:
    """What they wrote is on the bridges' own streams too."""
    for stream in [commands_stream(""), *map(str, client.scan_iter(match=f"{HOUSE_STREAM_PREFIX}*", count=_PAGE))]:
        after = "-"
        while page := client.xrange(stream, min=after, count=_PAGE):
            if theirs := [entry for entry, fields in page if _is_from(user, fields)]:
                client.xdel(stream, *theirs)
            after = f"({page[-1][0]}"


def _is_from(user: str, fields: dict[str, str]) -> bool:
    key = fields.get("session_key")
    if not key and fields.get("params"):
        params = json.loads(fields["params"])
        key = (params.get("sessionKey") or params.get("session_key")) if isinstance(params, dict) else None
    return bool(key or fields.get("user_id")) and session_user(key, fields.get("user_id")) == user


def _delete_transcripts(client: Any, chats: Iterable[tuple[str, str]], marks: set[str]) -> None:
    """Returns once every bridge that has one of these chats, or the workspace, has deleted its part."""
    installed = {harness for harness in HARNESSES if client.exists(mansion_versions_key(harness))}
    waiting = {harness for harness, _ in chats if harness in HARNESSES}
    if any(not harness for harness, _ in chats):
        waiting |= installed
    waiting |= installed & {WORKSPACE_HARNESS}
    # A mark nobody waits for could be read after the name is somebody else's.
    ids = {chat for _, chat in chats} | (marks if WORKSPACE_HARNESS in waiting else set())
    if not ids:
        return
    client.sadd(KEY, *ids)
    client.xadd(commands_stream(""), {"action": ACTION}, maxlen=1000, approximate=True)
    until = time.monotonic() + WAIT_SECONDS
    while True:
        waiting = {harness for harness in waiting if not all(client.smismember(deleted_key(harness), *ids))}
        if not waiting:
            return
        if time.monotonic() >= until:
            names = " and ".join(sorted(BACKEND_LABELS[harness] for harness in waiting))
            raise BridgeSilent(f"The {names} bridge didn't answer, so its copies of the chats may still be there. "
                               "Check that it is running, then try again.")
        time.sleep(0.5)
