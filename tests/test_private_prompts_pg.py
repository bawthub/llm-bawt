"""TASK-3968: a private conversation's words never reach a table, and what an
earlier version saved is removed at startup."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.request_identity import IdentityConflict
from llm_bawt.service.recovery.sweep import RecoverySweep
from llm_bawt.service.turn_admission import reserve_turn
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.sessions.private_prompts import (
    LOST_MESSAGE, PLACEHOLDER, PROMPT_KEY, PrivatePromptLost, PrivatePromptStore,
)
from tests.test_inter_bot_delivery import delivery_store  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]
SECRET = "the-private-words"


def _payload(content=SECRET, **extra):
    return {"messages": [{"role": "user", "content": content}], **extra}


def _session(store, bot, private):
    TurnLogStore(store.config)
    sid = str(uuid.uuid4())
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at, is_private)
            VALUES (:id, :bot, 'operator', 'archived', now(), :private)
        """), {"id": sid, "bot": bot, "private": private})
    return sid


def _send(store, sender, target, sid):
    message_id = str(uuid.uuid4())
    return store.enqueue(
        sender_bot_id=sender, target_bot_id=target, message=SECRET,
        payload=_payload(bot_id=target, user="operator", session_id=sid, user_message_id=message_id,
                         client_system_context=SECRET),
        user_message_id=message_id,
    )


def _stored(store, target):
    with store.engine.connect() as conn:
        return "\n".join(str(row[0]) for table, column in (
            ("inter_bot_deliveries", "target_bot_id"), ("turn_logs", "bot_id"))
            for row in conn.execute(sa_text(f"SELECT row_to_json(t)::text FROM {table} t WHERE {column}=:bot"),
                                    {"bot": target}))


@pytest.mark.parametrize("private", [True, False])
def test_queue_row_and_reservation_hold_no_private_words_but_dispatch_gets_them(delivery_store, private):  # noqa: F811
    from llm_bawt.sessions.private_prompts import PRIVATE_PROMPTS

    store, sender, target = delivery_store
    record, _ = _send(store, sender, target, _session(store, target, private))
    claimed = store.claim_next(target, claim_owner="test", steer_capable=False)
    assert claimed is not None and claimed.id == record.id
    assert (SECRET in _stored(store, target)) is not private
    payload = PRIVATE_PROMPTS.restore(store.payload(record.id))
    assert payload["messages"] == [{"role": "user", "content": SECRET}]
    assert payload["client_system_context"] == SECRET and PROMPT_KEY not in payload


def test_an_approval_reservation_of_a_private_session_holds_no_words(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    for private in (True, False):
        turn_id = f"turn-{uuid.uuid4().hex}"
        reserve_turn(store.engine, turn_id=turn_id, bot_id=target, user_id="operator", user_prompt=SECRET,
                     request_json=_payload(session_id=_session(store, target, private)),
                     trigger_message_id=None, owner="claim")
        assert (SECRET in _stored(store, target)) is not private
        with store.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM turn_logs WHERE id=:id"), {"id": turn_id})


def test_startup_removes_saved_private_text_and_nothing_else(delivery_store):  # noqa: F811
    from llm_bawt.memory.postgresql import _sanitize_table_name

    store, sender, target = delivery_store
    sids = {private: _session(store, target, private) for private in (True, False)}
    turns = {}
    partition = _sanitize_table_name(target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            f"CREATE TABLE messages_p_{partition} PARTITION OF messages FOR VALUES IN ('{partition}')"))
        for private, sid in sids.items():
            conn.execute(sa_text("""
                INSERT INTO messages (id, bot_id, role, content, timestamp, session_id)
                VALUES (:id, :bot, 'assistant', :text, 1, :sid)
            """), {"id": str(uuid.uuid4()), "bot": partition, "text": SECRET, "sid": sid})
            for state in ("published", "pending"):
                turns[private, state] = turn_id = f"turn-{uuid.uuid4().hex}"
                conn.execute(sa_text("""
                    INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                        request_json, response_text, reasoning, terminal_snapshot_json, terminal_protocol_state,
                        history_session_id, ended_at)
                    VALUES (:id, now(), '/test', true, :bot, 'operator', 'ok', :text, :req, :text, :text, :req,
                        :state, :sid, now())
                """), {"id": turn_id, "bot": target, "text": SECRET, "req": json.dumps(_payload()),
                       "state": state, "sid": sid})
            # A finished row from before the fix, whose payload still has the text.
            conn.execute(sa_text("""
                INSERT INTO inter_bot_deliveries (id, sender_bot_id, target_bot_id, message, payload_json,
                    metadata_json, status, turn_id, idempotency_key, user_message_id,
                    author_entity_type, author_entity_id)
                SELECT :id, :sender, :bot, CAST(:text AS text), CAST(:payload AS jsonb), '{}'::jsonb,
                    'DELIVERED', :id, :id, :id, 'bot', :sender
            """), {"id": str(uuid.uuid4()), "sender": sender, "bot": target,
                   "text": SECRET, "payload": json.dumps(_payload(session_id=sid))})

    def run(dry_run):
        report = asyncio.run(RecoverySweep(store.engine).run(
            dry_run=dry_run, bots=[target], steps=["private_leftovers"]))
        assert SECRET not in json.dumps(report)
        return report["steps"][0]

    assert [entry["session_id"] for entry in run(True)["planned"]] == [sids[True]]
    done = run(False)["done"]
    assert [(e["session_id"], e["messages"], e["turns"], e["deliveries"]) for e in done] == [(sids[True], 1, 1, 1)]
    with store.engine.connect() as conn:
        left = conn.execute(sa_text("SELECT session_id FROM messages WHERE session_id = ANY(:ids)"),
                            {"ids": list(sids.values())}).scalars().all()
        rows = {row["id"]: str(dict(row)) for row in conn.execute(sa_text(
            "SELECT * FROM turn_logs WHERE bot_id=:bot"), {"bot": target}).mappings()}
        queued = dict(conn.execute(sa_text(
            "SELECT payload_json->>'session_id', message || payload_json::text FROM inter_bot_deliveries"
            " WHERE target_bot_id=:bot"), {"bot": target}).all())
    assert left == [sids[False]]
    # An unfinished publication is left for its own recovery to finish first.
    assert {key: SECRET in rows[turn_id] for key, turn_id in turns.items()} == {
        (True, "published"): False, (True, "pending"): True,
        (False, "published"): True, (False, "pending"): True}
    assert SECRET not in queued[sids[True]] and SECRET in queued[sids[False]]
    assert run(False)["found"] == []


def test_a_lost_prompt_is_refused_and_a_resend_supplies_it_again():
    first = PrivatePromptStore()
    row = first.hide(_payload(session_id="s"), session_id="s", key="bot:m1")
    assert SECRET not in json.dumps(row) and row["session_id"] == "s"
    restarted = PrivatePromptStore()
    with pytest.raises(PrivatePromptLost, match="Send it again"):
        restarted.restore(row)
    assert restarted.text(row) is None and LOST_MESSAGE
    restarted.hide(_payload(session_id="s"), session_id="s", key="bot:m1")
    assert restarted.restore(row)["messages"][0]["content"] == SECRET
    with pytest.raises(IdentityConflict):
        restarted.hide(_payload("other words"), session_id="s", key="bot:m1")
    restarted.end("s")
    assert restarted.text(row) is None


def test_a_retry_note_survives_and_held_prompts_expire():
    now = [0.0]
    store = PrivatePromptStore(ttl=10, clock=lambda: now[0])
    row = store.hide(_payload(), session_id="s", key="k")
    row["messages"][0]["content"] = f"Restart note.\n\n{PLACEHOLDER}"
    assert store.restore(row)["messages"][0]["content"] == f"Restart note.\n\n{SECRET}"
    now[0] = 11
    with pytest.raises(PrivatePromptLost):
        store.restore(row)
