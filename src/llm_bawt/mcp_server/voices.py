"""Which voices this install can speak with, for a bot choosing one (TASK-5156).

The voice server decides: it lists the voices, and its check makes the same
choice a spoken line makes. A bot never learns a voice is unusable by going
silent.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.bawthub_auth import voice_backend_auth
from llm_bawt.calls.live_voices import VOICE_IDS as CALL_ONLY_VOICES

#: A voice list can be over a thousand long (Azure); a bot gets the closest few.
MAX_LISTED = 30
_TIMEOUT_S = 20.0
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
#: How people say it -> the words a voice's details use.
_SAID = {
    "man": "male", "masculine": "male", "guy": "male", "woman": "female", "feminine": "female", "lady": "female",
    "british": "en-gb", "english": "en", "american": "en-us", "australian": "en-au", "irish": "en-ie",
    "indian": "en-in", "canadian": "en-ca", "french": "fr", "german": "de", "spanish": "es", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "korean": "ko", "chinese": "zh", "hindi": "hi", "arabic": "ar",
}
_FILLER = frozenset({"a", "an", "the", "voice", "accent", "with", "and", "or", "please"})


class VoicesUnreadable(Exception):
    """The voice server couldn't be asked; the text says why, for the user."""


async def _get(path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    from llm_bawt.integrations.home_audio import HomeAudioSettings
    from llm_bawt.utils.config import Config

    try:
        base = (await asyncio.to_thread(HomeAudioSettings.load, Config())).voice_url()
    except ValueError as error:  # voice is off, in words for the user
        raise VoicesUnreadable(str(error)) from None
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as http:
            response = await http.get(base + path, params=params, timeout=_TIMEOUT_S, auth=voice_backend_auth())
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise VoicesUnreadable("The voice server can't be reached right now, so voices can't be checked. "
                               "Try again in a moment.") from error


async def voice_problem(voice: str) -> str | None:
    """Why ``voice`` can't be spoken right now, or None when it can."""
    answer = await _get("/v1/tts/voices/check", {"voice": voice})
    if answer.get("ok") is True:
        return None
    if voice.lower() in CALL_ONLY_VOICES:
        return f"{voice} is a voice for OpenAI Narrator on calls, not one a bot can speak with"
    return str(answer.get("reason") or "This voice isn't available here")


def _words(text: Any) -> set[str]:
    found = set(_WORD.findall(str(text or "").lower()))
    return found | {part for word in found for part in word.split("-")}


def _asked(query: str) -> list[str]:
    words = [word for word in _WORD.findall(query.lower()) if word not in _FILLER]
    return list(dict.fromkeys(_SAID.get(word, word) for word in words))


def _details(voice: dict[str, Any]) -> set[str]:
    extras = voice.get("extras") or {}
    return set().union(*(_words(value) for value in (
        voice.get("id"), voice.get("name"), voice.get("description"), voice.get("provider"),
        extras.get("locale"), extras.get("gender"), extras.get("source_label"))))


def _row(voice: dict[str, Any]) -> dict[str, Any]:
    extras = voice.get("extras") or {}
    row = {"id": voice.get("id"), "name": voice.get("name"), "engine": voice.get("provider"),
           "gender": str(extras.get("gender") or "").lower(), "locale": extras.get("locale")}
    return {key: value for key, value in row.items() if value}


def _closest(voices: list[dict[str, Any]], asked: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """The voices matching the most of what was asked, and the words none of them match."""
    if not asked:
        return voices, []
    scored = [({word for word in asked if word in _details(voice)}, voice) for voice in voices]
    best = max((len(hits) for hits, _ in scored), default=0)
    if not best:
        return [], asked
    close = [(hits, voice) for hits, voice in scored if len(hits) == best]
    met = set().union(*(hits for hits, _ in close))
    return [voice for _, voice in close], [word for word in asked if word not in met]


async def find_voices(query: str) -> dict[str, Any]:
    """The voices closest to ``query`` that can be spoken now, and those that need a connection first."""
    engines = {row["name"]: row for row in (await _get("/v1/tts/providers")).get("providers") or []}
    listed = (await _get("/v1/tts/voices", {"all": "true", "only_available": "false"})).get("voices") or []
    ready, unconnected = [], []
    for voice in listed:
        engine = engines.get(voice.get("provider"), {})
        if engine.get("healthy") and not (voice.get("extras") or {}).get("unavailable_reason"):
            ready.append(voice)
        elif engine and not engine.get("configured"):
            unconnected.append(voice)
    asked = _asked(query)
    close, unmatched = _closest(ready, asked)
    result: dict[str, Any] = {"voices": [_row(voice) for voice in close[:MAX_LISTED]]}
    if not close:
        result["note"] = f"None of the {len(ready)} voices that can speak now match."
    elif len(close) > MAX_LISTED:
        result["note"] = (f"{MAX_LISTED} of {len(close)}. Narrow it with a locale and gender, "
                          "such as 'en-GB male'.")
    if unmatched:
        result["not_matched"] = unmatched
    if later := _closest(unconnected, asked)[0]:
        result["need_connection"] = [_row(voice) for voice in later[:MAX_LISTED]]
    if missing := sorted(name for name, engine in engines.items() if not engine.get("configured")):
        result["engines_not_connected"] = missing
    if down := sorted(name for name, engine in engines.items()
                      if engine.get("configured") and not engine.get("healthy")):
        result["engines_not_working"] = down
    return result
