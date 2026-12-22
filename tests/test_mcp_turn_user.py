"""TASK-3807: MCP tools act for the user whose turn it is, without DEFAULT_USER."""

from __future__ import annotations

import asyncio
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from cryptography.fernet import Fernet

from llm_bawt.mcp_server import home_audio_tools, media_generation_tools, pdf_tools, turn_user
from llm_bawt.mcp_server import profile_tools as _profile_tools  # noqa: F401
from llm_bawt.mcp_server.task_association import (
    reset_current_task_turn_capability,
    set_current_task_turn_capability,
)
from llm_bawt.task_turn_context import mint_task_turn_context

profile_tools = sys.modules["llm_bawt.mcp_server.profile_tools"]


@pytest.fixture(autouse=True)
def no_default_user(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_SECRET_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr("llm_bawt.service.providers.crypto._fernet", None)
    monkeypatch.setattr(turn_user, "default_user_id", lambda: "")


@pytest.fixture
def casey_turn(no_default_user):
    # identity_only is what regular (non-agent) chat bots send.
    token = set_current_task_turn_capability(mint_task_turn_context(
        session_id=str(uuid.uuid4()), turn_id=f"turn-{uuid.uuid4().hex}", trigger_message_id=str(uuid.uuid4()),
        bot_id="helper", user_id="casey", identity_only=True))
    yield
    reset_current_task_turn_capability(token)


def test_order_is_explicit_then_turn_then_default(casey_turn, monkeypatch):
    monkeypatch.setattr(turn_user, "default_user_id", lambda: "owner")
    assert turn_user.resolve_user_id(" sam ") == "sam"
    assert turn_user.resolve_user_id(None) == "casey"


def test_default_is_used_without_a_turn(monkeypatch):
    monkeypatch.setattr(turn_user, "default_user_id", lambda: "owner")
    assert turn_user.resolve_user_id("  ") == "owner"


def test_no_user_is_never_invented():
    token = set_current_task_turn_capability("not-a-capability")
    try:
        with pytest.raises(ValueError) as error:
            turn_user.resolve_user_id(None)
    finally:
        reset_current_task_turn_capability(token)
    assert "DEFAULT_USER" not in str(error.value)
    assert pdf_tools._owner() is None


def test_generate_image_reaches_the_provider_key_check(casey_turn, monkeypatch):
    monkeypatch.setattr(media_generation_tools, "get_media_store", MagicMock())
    monkeypatch.setattr(media_generation_tools.availability, "configured_providers", lambda kind: [])
    monkeypatch.setattr(media_generation_tools.availability, "no_image_provider_reason", lambda: "no key")
    result = asyncio.run(media_generation_tools.generate_image(prompt="a lake"))
    assert result == [{"error": "no key"}]


def test_home_audio_belongs_to_the_turn_user(casey_turn, monkeypatch):
    store = MagicMock()
    monkeypatch.setattr(home_audio_tools.HomeAudioSettings, "load",
                        lambda config: home_audio_tools.HomeAudioSettings(
                            targets=("kitchen",), tts_url="http://voice.test", media_base_url="http://192.0.2.10:8642"))
    monkeypatch.setattr(home_audio_tools, "_store", lambda config: store)
    asyncio.run(home_audio_tools.home_audio_enqueue(
        target="kitchen", bot_id="helper", idempotency_key="k", asset_id="ma_1"))
    assert store.enqueue.call_args.args[0]["user_id"] == "casey"


@pytest.mark.parametrize("origin", ["", "https://app.example.test"])
def test_speech_asset_belongs_to_the_turn_user(casey_turn, monkeypatch, origin):
    client = MagicMock(render=AsyncMock(return_value=b"wav"))
    media = MagicMock()
    monkeypatch.setattr(home_audio_tools, "_voice", lambda bot_id, voice: "voice")
    monkeypatch.setattr(home_audio_tools.HomeAudioSettings, "load", lambda config: MagicMock())
    monkeypatch.setattr(home_audio_tools, "HomeAudioClient", lambda *args: client)
    monkeypatch.setattr(home_audio_tools, "wav_duration", lambda raw: 1.0)
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: media)
    media.upload.return_value.id = "ma_1"
    monkeypatch.setattr(home_audio_tools, "Config", lambda: SimpleNamespace(PUBLIC_ORIGIN=origin))
    result = asyncio.run(home_audio_tools.speech_generate(text="hi", bot_id="helper"))
    assert media.upload.call_args.kwargs["owner_user_id"] == "casey"
    # The user opens the signed-in route; bots download from the server.
    assert result["playback_url"] == f"{origin}/api/chat/uploads/ma_1#speech.wav"
    assert result["download_path"] == "/v1/uploads/ma_1"


def test_pdf_belongs_to_the_turn_user(casey_turn):
    assert pdf_tools._owner() == "casey"


def test_profile_defaults_to_the_turn_user(casey_turn, monkeypatch):
    manager = MagicMock()
    manager.get_user_profile_summary.return_value = "summary"
    monkeypatch.setattr(profile_tools, "_get_profile_manager", lambda: manager)
    assert asyncio.run(profile_tools.profile(action="summary")) == "summary"
    assert manager.get_user_profile_summary.call_args.args[0] == "casey"
