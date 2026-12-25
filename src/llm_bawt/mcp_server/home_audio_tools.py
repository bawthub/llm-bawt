"""Focused speech-generation and home-playback tools; the app owns execution."""
from __future__ import annotations

import asyncio
from typing import Annotated

import httpx
from agent_bridge.shared_tls import shared_tls
from mcp.types import ToolAnnotations
from pydantic import Field

from llm_bawt.integrations.home_audio import HomeAudioClient, HomeAudioSettings, wav_duration
from llm_bawt.integrations.home_audio_store import HomeAudioStore
from llm_bawt.mcp_server.turn_user import current_private_session, resolve_user_id
from llm_bawt.utils.config import Config
from .registry import mcp
from .tool_access import Access

Text = Annotated[str, Field(min_length=1, max_length=4000)]
Identifier = Annotated[str, Field(min_length=1, max_length=128)]


def _store(config):
    from llm_bawt.utils.db import get_shared_engine
    return HomeAudioStore(get_shared_engine(config))


def _voice(bot_id: str, voice: str | None) -> str:
    if voice and voice.strip():
        return voice.strip()
    from llm_bawt.bots import get_bot, refresh_bots
    from llm_bawt.voice_resolution import effective_voice_for_bot
    refresh_bots()
    bot = get_bot(bot_id)
    resolved = effective_voice_for_bot(Config(), bot) if bot is not None else None
    if resolved is None or not resolved.voice:
        raise ValueError(
            "No voice configured for this bot and no global default voice; supply voice explicitly"
        )
    return resolved.voice


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "List allowed Home Assistant speakers/displays, state, and voice catalog URL. "
        "Read-only."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def home_audio_devices() -> dict:
    """List allowed home audio targets and available voice catalog location."""
    config = Config()
    settings = (await asyncio.to_thread(HomeAudioSettings.load, config)).require_targets(config)
    async with httpx.AsyncClient(verify=shared_tls()) as http:
        client = HomeAudioClient(config, settings, http)
        return {"devices": await client.devices(),
                "voices_url": settings.tts_url.rstrip("/") + "/v1/tts/voices"}


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Store a WAV; no playback. Voice or bot default only. Returns asset_id for "
        "home_audio_enqueue; playback_url for people."
    ),
)
async def speech_generate(text: Text, bot_id: Identifier, voice: str | None = None,
                          user_id: str | None = None) -> dict:
    """Generate a stored WAV using an explicit or bot-default voice. No playback."""
    from llm_bawt.media import get_media_store
    from llm_bawt.media.serializers import public_urls
    if not text.strip():
        raise ValueError("Speech text must not be blank")
    owner = await asyncio.to_thread(resolve_user_id, user_id)  # before rendering, so no output is lost
    private_session = await asyncio.to_thread(current_private_session)
    config = Config()
    resolved = await asyncio.to_thread(_voice, bot_id, voice)
    settings = await asyncio.to_thread(HomeAudioSettings.load, config)
    async with httpx.AsyncClient(verify=shared_tls()) as http:
        client = HomeAudioClient(config, settings, http)
        raw = await client.render(text, resolved)
        asset = await asyncio.to_thread(get_media_store().upload, raw_bytes=raw,
                                       original_mime="audio/wav", source="tool_generated",
                                       owner_user_id=owner, filename="speech.wav",
                                       private_session=private_session)
        return {"asset_id": asset.id, "voice": resolved, "duration_seconds": wav_duration(raw),
                # For a person: BawtHub's signed-in route, not the server's own
                # address, which a browser can't authenticate to. The fragment
                # tells BawtHub's markdown to show a player (TASK-3835).
                "playback_url": public_urls(asset.id, "file", config.PUBLIC_ORIGIN)["url"] + "#speech.wav",
                "download_path": f"/v1/uploads/{asset.id}"}


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Audible: queue text or a generated WAV asset_id to an explicit target. Shared FIFO, "
        "waits for idle, expires after five minutes. Reuse idempotency_key; queued is not "
        "played."
    ),
)
async def home_audio_enqueue(target: Identifier, bot_id: Identifier, idempotency_key: Identifier,
                             text: Text | None = None, asset_id: str | None = None,
                             voice: str | None = None, user_id: str | None = None) -> dict:
    """Queue exactly one of text or a generated WAV asset. Audible, asynchronous."""
    if bool(text) == bool(asset_id):
        raise ValueError("Supply exactly one of text or asset_id")
    if text is not None and not text.strip():
        raise ValueError("Speech text must not be blank")
    if asset_id and voice:
        raise ValueError("voice cannot modify an existing asset")
    config = Config()
    settings = (await asyncio.to_thread(HomeAudioSettings.load, config)).require_ready(config)
    if target not in settings.targets:
        raise ValueError("Target is not allowed; use home_audio_devices")
    resolved = await asyncio.to_thread(_voice, bot_id, voice) if text else None
    payload = {"target": target, "bot_id": bot_id, "text": text, "asset_id": asset_id,
               "voice": resolved, "user_id": await asyncio.to_thread(resolve_user_id, user_id)}
    store = await asyncio.to_thread(_store, config)
    return await asyncio.to_thread(store.enqueue, payload, idempotency_key)


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Read announcement state and errors. completed means observed playback completion; "
        "interrupted/failed may have played partially and are never auto-replayed."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def home_audio_status(job_id: Identifier) -> dict:
    """Read a durable announcement outcome; queued is not played."""
    store = await asyncio.to_thread(_store, Config())
    job = await asyncio.to_thread(store.get, job_id)
    return job or {"error": "Announcement not found"}


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Cancel only a queued announcement. Does not stop preparing/playing jobs; inspect "
        "returned status."
    ),
)
async def home_audio_cancel(job_id: Identifier) -> dict:
    """Cancel only a queued announcement; cannot stop active playback."""
    store = await asyncio.to_thread(_store, Config())
    job = await asyncio.to_thread(store.cancel, job_id)
    return job or {"error": "Announcement not found"}
