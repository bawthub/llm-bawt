"""_persist_bot_profile provisions storage only after a successful create."""
from __future__ import annotations

import asyncio
import base64
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from xml.etree import ElementTree

import pytest
from fastapi import HTTPException

from llm_bawt.runtime_settings import BotAlreadyExists
from llm_bawt.service.routes import settings as routes
from llm_bawt.utils.bot_partition import BotSlugRefused

PAYLOAD = {"slug": "fresh", "name": "Fresh", "system_prompt": "hi"}


@contextmanager
def _env(*, previous=None, create_error=None, avatar=None):
    profile = SimpleNamespace(slug="fresh", avatar=avatar, avatar_render=None)
    store = MagicMock(engine=object())
    store.get.return_value = previous
    store.upsert.return_value = profile
    create = MagicMock()
    if create_error:
        create.return_value.create.side_effect = create_error
    else:
        create.return_value.create.return_value = profile
    provision = AsyncMock()
    with patch.multiple(
        routes,
        get_service=MagicMock(return_value=SimpleNamespace(config=object())),
        get_bot_profile_store=MagicMock(return_value=store),
        get_runtime_settings_store=MagicMock(return_value=SimpleNamespace(engine=object())),
        _validate_profile_payload=MagicMock(),
        ProfileRouteGate=MagicMock(),
        ProfileSaveGuard=MagicMock(),
        ProfileSwitchGate=MagicMock(),
        BotCreateTransaction=create,
        _provision_bot_storage=provision,
        _reload_bot_registry=MagicMock(),
        _reload_service_model_catalog=MagicMock(),
        _invalidate_bot_instance_cache=MagicMock(),
        _clear_session_model_overrides=MagicMock(),
        _rotate_threads_on_runtime_switch=MagicMock(return_value=[]),
        _to_profile_response=MagicMock(return_value="response"),
        _effective_bot_settings=MagicMock(return_value={}),
        _profile_tags=MagicMock(return_value={}),
        _publish_bot_profile_changed=AsyncMock(),
        _publish_runtime_switch_threads=AsyncMock(),
        schedule_avatar_render_fill=MagicMock(),
    ):
        yield provision


def test_successful_create_provisions_the_new_bots_storage():
    with _env() as provision:
        assert asyncio.run(routes._persist_bot_profile(dict(PAYLOAD), create_only=True)) == "response"
    provision.assert_awaited_once()
    assert provision.await_args.args[1] == "fresh"


@pytest.mark.parametrize("avatar", ["🤖", "https://example.com/avatar.png"])
def test_bot_create_preserves_avatar_without_fetching_it(avatar):
    payload = {**PAYLOAD, "avatar": avatar}
    with _env(), patch("llm_bawt.media.avatar.urllib.request.urlopen") as fetch:
        assert asyncio.run(routes._persist_bot_profile(payload, create_only=True)) == "response"
    fetch.assert_not_called()
    assert payload["avatar"] == avatar
    assert payload["avatar_render"] is None


def test_new_rook_bot_gets_its_bundled_render_with_no_network():
    payload = {**PAYLOAD, "avatar": "♖"}
    with _env(), patch("llm_bawt.media.avatar.urllib.request.urlopen") as fetch:
        asyncio.run(routes._persist_bot_profile(payload, create_only=True))
    fetch.assert_not_called()
    prefix, _, body = payload["avatar_render"].partition(",")
    assert prefix == "data:image/svg+xml;base64"
    assert ElementTree.fromstring(base64.b64decode(body)).tag.endswith("svg")


def test_bot_create_with_avatar_fills_its_render_afterwards():
    with _env(avatar="🤖"):
        asyncio.run(routes._persist_bot_profile({**PAYLOAD, "avatar": "🤖"}, create_only=True))
        routes.schedule_avatar_render_fill.assert_called_once()
        assert routes.schedule_avatar_render_fill.call_args.args[1] == ["fresh"]


def test_profile_update_does_not_provision():
    with _env(previous=SimpleNamespace(slug="fresh", avatar=None)) as provision:
        asyncio.run(routes._persist_bot_profile(dict(PAYLOAD), create_only=False))
    provision.assert_not_awaited()


def test_refused_create_does_not_provision():
    with _env(create_error=BotAlreadyExists("fresh")) as provision:
        with pytest.raises(HTTPException) as refused:
            asyncio.run(routes._persist_bot_profile(dict(PAYLOAD), create_only=True))
    assert refused.value.status_code == 409
    provision.assert_not_awaited()


@pytest.mark.parametrize("status,message", [(422, "Bot ID is too long"), (409, "too close to another bot's")])
def test_an_unusable_id_is_refused_with_what_to_change(status, message):
    with _env(create_error=BotSlugRefused(message, status)) as provision:
        with pytest.raises(HTTPException) as refused:
            asyncio.run(routes._persist_bot_profile(dict(PAYLOAD), create_only=True))
    assert (refused.value.status_code, refused.value.detail) == (status, message)
    provision.assert_not_awaited()
