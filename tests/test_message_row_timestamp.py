"""TASK-1234 Fix 3: a retry must not move a user message's timestamp.

Incident a67418db: Operator's user row moved from ~20:30:09 to 20:39:01 when the
durable delivery was retried, landing it after Al's 20:37:16 reply. The user
row's timestamp is first-write-wins; assistant partial->final upserts keep
refreshing theirs.
"""
from __future__ import annotations

import pytest
from sqlalchemy import select

from llm_bawt.memory.message_store import MessageRowStore
from tests.support.message_rows import message_rows

__all__ = ["message_rows"]
pytestmark = pytest.mark.integration

ORIGINAL = 1792629009.0   # 20:30:09, first write
AL_REPLY = 1792629436.3   # 20:37:16, another bot's row in between
RETRY = 1792629541.2      # 20:39:01, the retried write


def _timeline(store: MessageRowStore) -> list[tuple[str, float, str]]:
    with store.engine.connect() as conn:
        result = conn.execute(
            select(store.table.c.id, store.table.c.timestamp, store.table.c.content)
            .order_by(store.table.c.timestamp)
        ).all()
    return [tuple(row) for row in result]


def test_retried_user_row_keeps_original_timestamp_and_order(message_rows):
    message_rows.upsert(message_id="a67418db", role="user", content="do the thing", timestamp=ORIGINAL,
                session_id="thread")
    message_rows.upsert(message_id="819d8f89", role="assistant", content="al reply", timestamp=AL_REPLY)
    message_rows.upsert(message_id="a67418db", role="user", content="do the thing (edited)", timestamp=RETRY,
                session_id="thread")

    assert _timeline(message_rows) == [
        ("a67418db", ORIGINAL, "do the thing (edited)"),
        ("819d8f89", AL_REPLY, "al reply"),
    ]


def test_assistant_partial_to_final_still_refreshes_timestamp(message_rows):
    message_rows.upsert(message_id="asst-1", role="assistant", content="partial", timestamp=ORIGINAL,
                session_id="thread")
    message_rows.upsert(message_id="other", role="user", content="next", timestamp=AL_REPLY)
    message_rows.upsert(message_id="asst-1", role="assistant", content="final answer", timestamp=RETRY,
                session_id="thread")

    assert _timeline(message_rows) == [
        ("other", AL_REPLY, "next"),
        ("asst-1", RETRY, "final answer"),
    ]


def test_image_only_user_row_persists_but_blank_text_row_does_not(message_rows):
    # TASK-3212: the image-only row is the turn's trigger; steer readiness and
    # history join on it. A blank row without attachments is still skipped.
    refs = [{"asset_id": "ma_1", "kind": "image"}]
    message_rows.upsert(message_id="img", role="user", content="", timestamp=ORIGINAL, attachments=refs)
    message_rows.upsert(message_id="blank", role="user", content="  ", timestamp=AL_REPLY)
    message_rows.upsert(message_id="asst", role="assistant", content="", timestamp=RETRY, attachments=refs)

    assert _timeline(message_rows) == [("img", ORIGINAL, "")]
