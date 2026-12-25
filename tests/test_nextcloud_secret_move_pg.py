"""Plaintext Talk signing secrets leave the bot profile and its change history, on PostgreSQL."""
from __future__ import annotations

import json

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

from llm_bawt.integrations.nextcloud import signing
from llm_bawt.service.providers import crypto
from llm_bawt.service.providers.base import CredentialStore
from llm_bawt.utils.db import get_shared_engine
from tests.bot_tag_fixtures import insert_bot

pytestmark = pytest.mark.integration

SECRET = "synthetic-old-secret"
OLDER = "synthetic-older-secret"
ROOM = {"bot_id": 12, "conversation_token": "room123"}


def side(secret: str) -> dict:
    return {**ROOM, "secret": secret}


HISTORY = {
    # The bot that still has its room, first connected and then changed.
    "talk-live": [
        {"nextcloud_config": {"before": None, "after": side(OLDER)}, "name": {"before": "a", "after": "b"}},
        {"nextcloud_config": {"before": side(OLDER), "after": side(SECRET)}},
    ],
    # A deleted bot and one disconnected since: nothing in a profile leads here.
    "talk-gone": [{"nextcloud_config": {"before": None, "after": side(OLDER)}}],
    "talk-off": [{"nextcloud_config": {"before": side(OLDER), "after": None}}],
    "talk-none": [{"description": {"before": "secret", "after": "x"}}],
}


@pytest.fixture
def rig(private_app_pg, monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    monkeypatch.setattr(CredentialStore, "durable_key_problem", staticmethod(lambda: None))
    engine = get_shared_engine(private_app_pg)
    clean = [text("DELETE FROM bot_profile_changes WHERE bot_slug LIKE 'talk-%'"),
             text("DELETE FROM bot_profiles WHERE slug LIKE 'talk-%'"),
             text("DELETE FROM runtime_settings WHERE key LIKE '%talk-live'")]
    with engine.begin() as conn:
        insert_bot(conn, "talk-live", nextcloud_config=side(SECRET))
        insert_bot(conn, "talk-off")
        for slug, rows in HISTORY.items():
            for changes in rows:
                conn.execute(text("INSERT INTO bot_profile_changes (bot_slug, changed_by, changes)"
                                  " VALUES (:slug, 'test', CAST(:changes AS jsonb))"),
                             {"slug": slug, "changes": json.dumps(changes)})
    yield private_app_pg, engine
    with engine.begin() as conn:
        for statement in clean:
            conn.execute(statement)


def history(engine) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    with engine.connect() as conn:
        for slug, changes in conn.execute(text(
                "SELECT bot_slug, changes FROM bot_profile_changes WHERE bot_slug LIKE 'talk-%' ORDER BY id")):
            found.setdefault(slug, []).append(changes)
    return found


def test_the_change_history_loses_only_the_secrets(rig):
    config, engine = rig
    assert signing.SigningStore(config).clear_change_history() == 4
    assert history(engine) == {
        "talk-live": [
            {"nextcloud_config": {"before": None, "after": ROOM}, "name": {"before": "a", "after": "b"}},
            {"nextcloud_config": {"before": ROOM, "after": ROOM}},
        ],
        "talk-gone": [{"nextcloud_config": {"before": None, "after": ROOM}}],
        "talk-off": [{"nextcloud_config": {"before": ROOM, "after": None}}],
        "talk-none": HISTORY["talk-none"],
    }
    assert signing.SigningStore(config).clear_change_history() == 0


def test_the_history_is_cleared_even_when_the_move_cannot_run(rig, monkeypatch):
    config, engine = rig
    monkeypatch.setattr(CredentialStore, "durable_key_problem", staticmethod(lambda: "ephemeral_root"))
    signing.clear_change_history(config)
    assert signing.encrypt_plaintext_secrets(config) == 0
    assert SECRET not in json.dumps(history(engine)) and OLDER not in json.dumps(history(engine))
    assert signing.SigningStore(config).bots_with_plaintext() == ["talk-live"]


def test_the_profile_secret_moves_into_the_encrypted_record(rig):
    config, engine = rig
    assert signing.encrypt_plaintext_secrets(config) == 1
    store = signing.SigningStore(config)
    assert store.active_secret("talk-live") == SECRET
    with engine.connect() as conn:
        profile = conn.execute(text("SELECT nextcloud_config FROM bot_profiles WHERE slug='talk-live'")).scalar_one()
        saved = conn.execute(text("SELECT value_json FROM runtime_settings WHERE key LIKE '%talk-live'")).scalars().all()
    assert profile == {**ROOM, "signing": "encrypted"}
    assert saved and SECRET not in "".join(saved)
    assert signing.encrypt_plaintext_secrets(config) == 0
