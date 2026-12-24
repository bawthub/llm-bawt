"""The one helper that queues BawtHub's own messages to a bot (TASK-3991)."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import llm_bawt
from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.delivery.notice import announcer, send_system_notice


class _Store:
    def __init__(self, duplicate=False):
        self.duplicate, self.rows = duplicate, []

    def enqueue(self, **kwargs):
        self.rows.append(kwargs)
        return SimpleNamespace(id="d-1", target_bot_id=kwargs["target_bot_id"]), self.duplicate


def _send(store, **extra):
    return send_system_notice(store, "examplebot", "hello", key="k-1", kind="EXAMPLE", user="u-1",
                              metadata={"example": True}, **extra)


def test_a_notice_is_a_held_system_message_in_the_current_conversation():
    store = _Store()

    record, duplicate = _send(store, task_id="TASK-1")

    [row] = store.rows
    assert (record.id, duplicate) == ("d-1", False)
    assert (row["sender_bot_id"], row["target_bot_id"], row["on_gate"]) == (SYSTEM_BOT_ID, "examplebot", "hold")
    assert (row["idempotency_key"], row["message_kind"], row["task_id"]) == ("k-1", "EXAMPLE", "TASK-1")
    assert row["payload"] == {
        "bot_id": "examplebot", "user": "u-1", "session_id": None,
        "messages": [{"role": "user", "content": "hello"}],
        "prefer_steer": False, "reply_mode": "async", "augment_memory": False, "stream": True,
    }


def test_a_steer_only_notice_never_starts_a_turn():
    store = _Store()
    _send(store, steer_only=True)
    assert store.rows[0]["payload"]["steer_only"] is True and store.rows[0]["payload"]["prefer_steer"] is True


@pytest.mark.parametrize("duplicate,calls", [
    (False, [("announce", "d-1")]), (True, [("wake", "examplebot")]),
])
def test_a_new_notice_is_announced_and_a_duplicate_only_wakes(duplicate, calls):
    seen = []
    dispatcher = SimpleNamespace(announce_admitted=lambda record: seen.append(("announce", record.id)),
                                 wake=lambda bot: seen.append(("wake", bot)))
    _send(_Store(duplicate), announce=announcer(dispatcher))
    assert seen == calls


def test_a_failed_announcement_keeps_the_queued_notice():
    def broken(record, duplicate):
        raise RuntimeError("no loop")

    assert _send(_Store(), announce=broken)[0].id == "d-1"


def test_a_notice_in_the_callers_transaction_cannot_be_announced_early():
    store = _Store()
    with pytest.raises(ValueError, match="after the commit"):
        _send(store, connection=object(), announce=lambda record, duplicate: None)
    assert store.rows == []


def test_nothing_else_queues_system_messages_by_hand():
    root = Path(llm_bawt.__file__).parent
    by_hand = {str(path.relative_to(root)) for path in root.rglob("*.py")
               if re.search(r"sender_bot_id=SYSTEM_BOT_ID,", path.read_text())}
    assert by_hand == {
        "delivery/notice.py",
        "inter_bot_control_lane.py",      # a control row, on its own lane
        "service/setup_orientation.py",   # a new user's first chat, not a notice
    }
