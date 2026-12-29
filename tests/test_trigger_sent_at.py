"""TASK-3163: turn_start carries when a queued message was sent."""

from datetime import datetime, timezone
from types import SimpleNamespace

from llm_bawt.service.inter_bot_claims import trigger_delivery, trigger_sent_at
from llm_bawt.service.message_sent_times import user_sent_at


def _service(record):
    store = SimpleNamespace(get=lambda _id: record)
    return SimpleNamespace(dispatcher=SimpleNamespace(store=store))


def test_queued_turn_reports_delivery_creation_time():
    created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    request = SimpleNamespace(inter_bot_delivery_id="d1")
    assert trigger_sent_at(trigger_delivery(_service(SimpleNamespace(created_at=created)), request)) == created.timestamp()


def test_naive_timestamp_is_utc():
    created = datetime(2026, 1, 2, 3, 4, 5)
    request = SimpleNamespace(inter_bot_delivery_id="d1")
    expected = created.replace(tzinfo=timezone.utc).timestamp()
    assert trigger_sent_at(trigger_delivery(_service(SimpleNamespace(created_at=created)), request)) == expected


def test_direct_turn_has_no_sent_time():
    assert trigger_sent_at(trigger_delivery(_service(None), SimpleNamespace(inter_bot_delivery_id=None))) is None
    assert trigger_sent_at(trigger_delivery(_service(None), SimpleNamespace(inter_bot_delivery_id="gone"))) is None


def test_only_the_users_own_message_shows_when_it_was_sent():
    """TASK-4807: a bot's message or a scheduled one has no such time."""
    created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

    def record(author, **metadata):
        return SimpleNamespace(created_at=created, author_entity_type=author, metadata=metadata)

    assert user_sent_at(record("user")) == created.timestamp()
    assert user_sent_at(record("user", prompt_schedule={"id": "s"})) is None
    assert user_sent_at(record("bot")) is None
    assert user_sent_at(None) is None
