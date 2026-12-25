"""TASK-4176: open media pages hear of each file added to or removed from the library."""
from __future__ import annotations

import pytest

from tests.test_inter_bot_delivery import delivery_store  # noqa: F401  (fixture)
from tests.test_private_media_pg import env, picture  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def events(monkeypatch):
    sent: list = []

    def publish(bot_id, user_id, event, config=None):
        assert (bot_id, user_id, event["_type"]) == ("system", "__config__", "media_library_changed")
        assert isinstance(event["at"], int)
        sent.append((event["change"], event["item"]))
        return True

    monkeypatch.setattr("llm_bawt.redis_clients.publish_ui_event", publish)
    return sent


def test_an_added_and_a_deleted_file_carry_the_row_the_list_shows(env, events):  # noqa: F811
    asset_id = env.add().json()["asset_id"]
    listed = env.client.get("/v1/uploads", params={"q": asset_id}).json()["items"]
    assert events == [("added", listed[0])]
    assert env.add().json()["asset_id"] == asset_id  # same bytes: no new row
    assert len(events) == 1
    reply = env.client.delete(f"/v1/uploads/{asset_id}", headers={"X-Entity-Id": env.owner})
    assert reply.status_code == 204
    assert events[1:] == [("removed", listed[0])]
    assert env.db.delete(asset_id) is False and len(events) == 2


def test_a_list_read_after_a_change_is_newer_than_its_event(env, monkeypatch):  # noqa: F811
    at: list[int] = []
    monkeypatch.setattr("llm_bawt.redis_clients.publish_ui_event",
                        lambda bot, user, event, config=None: at.append(event["at"]))
    before = env.db.browse()["as_of"]
    env.add()
    assert before <= at[0] <= env.db.browse()["as_of"]


def test_private_files_are_announced_to_nobody(env, events, monkeypatch):  # noqa: F811
    monkeypatch.setattr("llm_bawt.sessions.private_attachments.bot_is_private", lambda bot: bot == "quiet")
    for params in ({"made_by": "quiet"}, {"session_id": env.session(True)}):
        env.store.delete(env.add(**params).json()["asset_id"])
    assert events == []


def test_new_bytes_in_a_named_slot_are_not_a_new_item(env, events):  # noqa: F811
    def save(data):
        return env.store.upload(data, "text/plain", "agent_attachment", env.owner, kind="file",
                                replace_key=f"test/{env.owner}")

    first = save(b"one")
    assert save(b"two").id == first.id
    assert [change for change, _ in events] == ["added"]
    env.store.delete(first.id)
    assert [change for change, _ in events] == ["added", "removed"]
