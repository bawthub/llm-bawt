"""TASK-4040: a new bot's ID must give it a storage name of its own (private PostgreSQL)."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from llm_bawt.bot_create_transaction import BotCreateTransaction
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.utils.bot_partition import MAX_BOT_SLUG, BotSlugRefused
from tests.bot_policy_helpers import warm_policy_resolver
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def store():
    config = require_test_db_config()
    return BotProfileStore(config)


def by_store(store, slug):
    return store.upsert({"slug": slug})


def by_create(store, slug):
    return BotCreateTransaction(store).create(
        {"slug": slug, "name": "Sample", "system_prompt": "hi", "tags": []}, {}, MagicMock(), MagicMock())


@pytest.fixture(params=[by_store, by_create])
def create(request, store):
    return lambda slug: request.param(store, slug)


def unique(length):
    return uuid.uuid4().hex.ljust(length, "x")


def saved(store, slug):
    with store.engine.connect() as conn:
        return conn.execute(text("SELECT 1 FROM bot_profiles WHERE slug=:s"), {"s": slug}).first() is not None


def test_the_longest_id_is_accepted_and_one_more_is_refused(store, create):
    longest = unique(MAX_BOT_SLUG)
    assert create(longest).slug == longest
    too_long = unique(MAX_BOT_SLUG + 1)
    with pytest.raises(BotSlugRefused, match=f"too long.*at most {MAX_BOT_SLUG}") as refused:
        create(too_long)
    assert refused.value.status_code == 422
    assert not saved(store, too_long)


def test_an_id_matching_a_live_bot_without_punctuation_is_refused(store, create):
    live = f"sample-{uuid.uuid4().hex[:12]}"
    store.upsert({"slug": live})  # no messages, sessions or storage yet
    twin = live.replace("-", "")
    with pytest.raises(BotSlugRefused, match="hyphens and other punctuation") as refused:
        create(twin)
    assert refused.value.status_code == 409 and live not in str(refused.value)
    assert not saved(store, twin)


def test_a_new_bot_cannot_take_over_any_row_a_purge_would_delete(store):
    slug = unique(20)
    with store.engine.begin() as conn:
        conn.execute(text("INSERT INTO agent_content_turns (id, bot_id, user_id, turn_id, trigger_message_id,"
                          " untrusted_seen) VALUES (:id, :slug, 'u', 't', 'm', false)"), {"id": slug, "slug": slug})
    with pytest.raises(HTTPException, match="its data is still here") as refused:
        by_create(store, slug)
    assert refused.value.status_code == 409 and not saved(store, slug)
    with store.engine.begin() as conn:
        conn.execute(text("DELETE FROM agent_content_turns WHERE id=:id"), {"id": slug})
    assert by_create(store, slug).slug == slug


def test_a_deleted_bots_id_is_refused_by_the_preset_plan_as_by_the_create(store):
    """TASK-5054: the plan said "create" for a deleted preset bot, then the create refused it."""
    from llm_bawt.service.setup_preset_state import _name_refusals

    slug, free = unique(20), unique(20)
    store.upsert({"slug": slug})
    assert store.delete(slug, drop_privacy_tags=False)
    refused = _name_refusals(store, [slug, free])
    assert list(refused) == [slug] and "its data is still here" in refused[slug]
    with pytest.raises(HTTPException) as raised:
        by_create(store, slug)
    assert raised.value.detail == refused[slug]
    assert by_create(store, free).slug == free


def test_a_bad_bot_saved_earlier_can_be_edited_and_does_not_stop_the_others(store):
    good, bad = unique(20), unique(MAX_BOT_SLUG + 8)
    store.upsert({"slug": good})
    store.upsert({"slug": unique(12)})
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET slug=:bad WHERE slug=("
                          "SELECT slug FROM bot_profiles WHERE slug<>:good ORDER BY created_at DESC LIMIT 1)"),
                     {"bad": bad, "good": good})
    assert store.upsert({"slug": bad, "description": "still editable"}).description == "still editable"
    access = warm_policy_resolver(store.engine).resolve_sync()
    assert good in access.readable_bots
    assert bad not in access.partitions and bad in access.private_bots
