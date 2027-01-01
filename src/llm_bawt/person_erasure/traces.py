"""What a person leaves outside the database: bridge transcripts and live streams.

The ids of their transcripts are on their chats, so they are parked in Redis before
those rows are committed away and handed to the bridges after. A rollback leaves the
chats and their transcripts alone; a failure in between is picked up by the next try.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text

from agent_bridge.deleted_chats import ACTION, KEY
from agent_bridge.houses import commands_stream
from agent_bridge.publisher import SYSTEM_EVENTS_PREFIX, UNIFIED_EVENTS_PREFIX, USER_ROWS_PREFIX

_PARKED = "agent:chats:erasing:"
_LEASES = "agent:house:*:lease:*"


def transcript_ids(conn, user: str) -> list[str]:
    """Every harness session their chats ran in, the released ones too."""
    return list(conn.execute(text("""
        WITH mine AS (SELECT CAST(session_metadata AS jsonb) AS m FROM sessions WHERE user_id = :user),
        ids AS (
            SELECT e.value AS id FROM mine, LATERAL jsonb_each_text(
                CASE WHEN jsonb_typeof(m->'agent_session_keys') = 'object' THEN m->'agent_session_keys'
                     ELSE '{}'::jsonb END) e
            UNION SELECT m->'agent_session_released'->>'key' FROM mine)
        SELECT id FROM ids WHERE id ~ '^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$'
        """), {"user": user}).scalars())


def park(client: Any, user: str, ids: list[str]) -> None:
    if client is not None and ids:
        client.sadd(_PARKED + user, *ids)


def delete(client: Any, user: str) -> None:
    """After the commit: have every bridge delete the transcripts, and drop their live streams."""
    if client is None:
        return
    parked = _PARKED + user
    if client.exists(parked):
        client.sunionstore(KEY, [KEY, parked])
        houses = {str(key).split(":")[2] for key in client.scan_iter(match=_LEASES)}
        for stream in sorted({commands_stream(""), *map(commands_stream, houses)}):
            client.xadd(stream, {"action": ACTION}, maxlen=1000, approximate=True)
        client.delete(parked)
    streams = [SYSTEM_EVENTS_PREFIX + user, USER_ROWS_PREFIX + user]
    streams += [key for key in map(str, client.scan_iter(match=f"{UNIFIED_EVENTS_PREFIX}*", count=500))
                if key.removeprefix(UNIFIED_EVENTS_PREFIX).partition(":")[2] == user]
    client.delete(*streams)
