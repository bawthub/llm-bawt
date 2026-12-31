"""BawtHub speech rendering and Home Assistant Cast transport.

The allowed speakers are chosen on the Home Assistant integration page and saved
in the global runtime setting `home_audio`; addresses default to this install's
own. Credentials reuse the HA integration; no keys or tokens belong here.
"""
from __future__ import annotations

import asyncio
import io
import re
import wave
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

import httpx

from llm_bawt.bawthub_auth import voice_backend_auth
from llm_bawt.integrations.ha_credentials import resolve_ha_credentials
from llm_bawt.providers.connection_secrets import ConnectionUnavailable
from llm_bawt.runtime_settings import RuntimeSettingsStore


SETTING = "home_audio"
_UNKNOWN_HOME = "unknown"  # never a base URL, so it matches no connection
SETUP_PATH = "/settings/integrations/home-assistant"
_ENTITY = re.compile(r"media_player\.[a-z0-9_]+")
_PLAY_MEDIA = 512  # Home Assistant's MediaPlayerEntityFeature.PLAY_MEDIA


def setup_message(config) -> str:
    """Where the owner turns announcements on; a link when the install knows its address."""
    origin = (getattr(config, "PUBLIC_ORIGIN", "") or "").strip().rstrip("/")
    return ("To use announcements, open Settings → Integrations → Home Assistant "
            f"({origin}{SETUP_PATH}), connect if needed, choose Announcement speakers and save.")


@dataclass(frozen=True)
class HomeAudioSettings:
    """What the global ``home_audio`` setting says, with this install's own addresses as defaults.

    ``targets`` is an explicit allowlist, not every HA media player; empty
    means announcements are off. ``home`` is the Home Assistant address the
    targets were chosen for: they never apply to a different one. ``load``
    fills it with the connected home, and :class:`HomeAudioClient` then refuses
    to talk to any other.
    """

    tts_url: str = ""
    media_base_url: str = ""
    targets: tuple[str, ...] = ()
    home: str = ""

    @classmethod
    def load(cls, config):
        # Read before the setting: an older choice naming no home gets one just
        # before the connection changes, so one still without belongs to this home.
        current = _current_home(config) or ""
        raw = RuntimeSettingsStore(config).get_scope_settings("global", "*").get(SETTING)
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("home_audio runtime setting must be an object")
        result = cls(**raw)
        result = replace(
            result,
            tts_url=result.tts_url or getattr(config, "VOICE_URL", "") or "",
            media_base_url=result.media_base_url or getattr(config, "PUBLIC_ORIGIN", "") or "",
        )
        for url in filter(None, (result.tts_url, result.media_base_url)):
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("home_audio URLs must be HTTP(S) base URLs without credentials/query/fragment")
        if not isinstance(result.targets, (tuple, list)) or not all(
            isinstance(target, str) and _ENTITY.fullmatch(target) for target in result.targets
        ):
            raise ValueError("home_audio targets must be a media_player allowlist")
        chosen_here = bool(current) and result.home in ("", current)
        return replace(result, targets=tuple(result.targets) if chosen_here else (), home=current)

    def voice_url(self) -> str:
        """The voice backend's base URL, without a trailing slash."""
        if not self.tts_url:
            raise ValueError("Voice is turned off on this install, so there is nothing to speak with. "
                             "Turn voice on in the installer's settings.")
        return self.tts_url.rstrip("/")

    def address_problem(self) -> str | None:
        """Why speakers can't play an announcement from this install, or None."""
        if not self.tts_url:
            return "Voice is turned off on this install, so announcements can't be spoken."
        host = urlsplit(self.media_base_url).hostname or ""
        if not host:
            return "This install has no address speakers can reach, so announcements can't play."
        if host == "localhost" or host.startswith("127.") or host == "::1":
            return (f"Speakers can't reach BawtHub at {self.media_base_url.rstrip('/')}: that address only works "
                    "on the computer it runs on. Give BawtHub a network address in the installer first.")
        return None

    def require_targets(self, config) -> HomeAudioSettings:
        """These settings, or a ValueError saying where speakers are chosen."""
        if not self.targets:
            raise ValueError(setup_message(config))
        return self

    def require_ready(self, config) -> HomeAudioSettings:
        """These settings, or a ValueError saying what stops an announcement."""
        self.require_targets(config)
        problem = self.address_problem()
        if problem:
            raise ValueError(problem)
        return self


def voice_on(config) -> bool:
    """Whether this install has a voice backend. The address says so, whatever setup recorded."""
    try:
        return bool(HomeAudioSettings.load(config).tts_url)
    except (TypeError, ValueError):  # a broken speaker setting doesn't turn the install's own voice off
        return bool(getattr(config, "VOICE_URL", ""))


def _current_home(config) -> str | None:
    try:
        credentials = resolve_ha_credentials(config)
    except ConnectionUnavailable:
        return None
    return credentials.base_url if credentials else None


def remember_home(config) -> None:
    """Tie an older saved choice, which names no home, to the current one.

    Called before the connection changes, so those speakers are not carried
    over to a different Home Assistant. With no usable connection to name, the
    choice is kept but applies nowhere until the owner chooses again.
    """
    store = RuntimeSettingsStore(config)
    raw = store.get_value("global", "*", SETTING)
    if not isinstance(raw, dict) or not raw.get("targets") or raw.get("home"):
        return
    store.set_value("global", "*", SETTING, {**raw, "home": _current_home(config) or _UNKNOWN_HOME})


class HomeChangedError(ValueError):
    """The connected Home Assistant is no longer the one these speakers belong to."""


class SpeakerError(ValueError):
    """Speakers couldn't be listed or saved; ``code`` is a stable public code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


async def _players(config, settings: HomeAudioSettings, http: httpx.AsyncClient) -> dict[str, dict]:
    """Every media player in ``settings.home``, and whether it can play a given clip."""
    if not settings.home:
        raise SpeakerError("ha_not_connected")
    try:
        states = await HomeAudioClient(config, settings, http)._ha("GET", "states")
    except HomeChangedError:
        raise SpeakerError("ha_changed") from None
    except httpx.HTTPStatusError as error:
        raise SpeakerError("ha_token_rejected" if error.response.status_code in (401, 403)
                           else "ha_unreachable") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        raise SpeakerError("ha_unreachable") from None
    except ValueError:  # no usable connection, or an answer that isn't JSON
        raise SpeakerError("ha_unreachable" if await asyncio.to_thread(_current_home, config)
                           else "ha_not_connected") from None
    if not isinstance(states, list):
        raise SpeakerError("ha_unreachable")
    players = {}
    for state in states:
        entity_id = state.get("entity_id") if isinstance(state, dict) else None
        if not isinstance(entity_id, str) or not _ENTITY.fullmatch(entity_id):
            continue
        attributes = state.get("attributes") or {}
        features = attributes.get("supported_features")
        players[entity_id] = {
            "entity_id": entity_id,
            "name": str(attributes.get("friendly_name") or entity_id),
            "available": state.get("state") not in {"unavailable", "unknown"},
            "compatible": isinstance(features, int) and bool(features & _PLAY_MEDIA),
        }
    return players


async def list_speakers(config, http: httpx.AsyncClient) -> dict:
    """The speakers an owner can allow, plus saved ones Home Assistant no longer has.

    A failed lookup still returns the saved choice, with ``error`` set.
    """
    settings = await asyncio.to_thread(HomeAudioSettings.load, config)
    allowed = list(settings.targets)
    error, players = None, {}
    try:
        players = await _players(config, settings, http)
    except SpeakerError as exc:
        error = exc.code
    shown = [p for p in players.values() if p["compatible"] or p["entity_id"] in allowed]
    shown += [{"entity_id": t, "name": t, "available": False} for t in allowed if t not in players]
    speakers = [{key: p[key] for key in ("entity_id", "name", "available")}
                for p in sorted(shown, key=lambda p: (p["name"].casefold(), p["entity_id"]))]
    return {"home": settings.home, "speakers": speakers, "allowed": allowed, "error": error, "problem": settings.address_problem()}


async def save_speakers(config, http: httpx.AsyncClient, targets: list[str], home: str) -> dict:
    """Replace the allowlist for ``home``, the one the choice was made from; empty turns announcements off.

    Every added speaker must exist in the connected home. Removing needs no
    lookup, so it works while Home Assistant is down.
    """
    targets = list(dict.fromkeys(targets))
    settings = await asyncio.to_thread(HomeAudioSettings.load, config)
    if targets and not settings.home:
        raise SpeakerError("ha_not_connected")
    if home != settings.home:
        raise SpeakerError("ha_changed")
    added = set(targets) - set(settings.targets)
    if added:
        players = await _players(config, settings, http)
        if any(not players.get(t, {}).get("compatible") for t in added):
            raise SpeakerError("unknown_speaker")

    def write():
        store = RuntimeSettingsStore(config)
        raw = store.get_value("global", "*", SETTING)
        raw = dict(raw) if isinstance(raw, dict) else {}
        if (_current_home(config) or "") != home:
            raise SpeakerError("ha_changed")
        raw["targets"] = targets
        raw.pop("home", None)
        if targets:
            # The home they were checked against: if the connection changes right
            # now, they still don't apply to the new one.
            raw["home"] = home
        store.set_value("global", "*", SETTING, raw)

    await asyncio.to_thread(write)
    return await list_speakers(config, http)


def wav_duration(raw: bytes) -> float:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2 or wav.getnchannels() not in (1, 2):
                raise ValueError("Expected 16-bit PCM WAV audio")
            expected = wav.getnframes() * wav.getnchannels() * wav.getsampwidth()
            if len(wav.readframes(wav.getnframes())) != expected:
                raise ValueError("Truncated WAV audio")
    except (wave.Error, EOFError, ZeroDivisionError) as exc:
        raise ValueError("Invalid WAV audio") from exc
    if not 0 < duration <= 300:
        raise ValueError("Speech must be between zero and five minutes")
    return duration


class HomeAudioClient:
    def __init__(self, config, settings: HomeAudioSettings, http: httpx.AsyncClient):
        self.settings = settings
        self.http = http
        self.config = config

    async def _ha(self, method: str, path: str, **kwargs):
        # Resolved per request (TASK-1476): the Integrations record first, so
        # a saved or rotated token is used without a restart.
        try:
            credentials = await asyncio.to_thread(resolve_ha_credentials, self.config)
        except ConnectionUnavailable as error:
            raise ValueError(f"Home Assistant connection unavailable: {error.code}") from None
        if credentials is None:
            raise ValueError("Home Assistant URL/token are not configured")
        if self.settings.home and credentials.base_url != self.settings.home:
            raise HomeChangedError("Home Assistant was switched to a different home; choose its speakers first")
        response = await self.http.request(method, credentials.base_url + "/api/" + path,
                                           headers={"Authorization": f"Bearer {credentials.token}"},
                                           timeout=15, **kwargs)
        response.raise_for_status()
        return response.json()

    async def devices(self) -> list[dict]:
        states = await self._ha("GET", "states")
        return [{"entity_id": s["entity_id"], "name": s.get("attributes", {}).get("friendly_name"),
                 "state": s["state"]} for s in states if s["entity_id"] in self.settings.targets]

    async def state(self, target: str) -> dict:
        if target not in self.settings.targets:
            raise ValueError("That speaker is not allowed for announcements; use home_audio_devices")
        return await self._ha("GET", f"states/{target}")

    async def render(self, text: str, voice: str) -> bytes:
        response = await self.http.post(self.settings.voice_url() + "/v1/tts/render",
                                        json={"text": text, "voice": voice}, timeout=190,
                                        auth=voice_backend_auth())
        response.raise_for_status()
        raw = response.content
        if len(raw) > 60_000_000:
            raise ValueError("Speech response is too large")
        wav_duration(raw)
        return raw

    def media_url(self, asset_id: str, version: str | None = None,
                  expires: int | None = None) -> str:
        """The asset's URL; with ``version`` and ``expires`` a signed speaker URL (TASK-2877)."""
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", asset_id):
            raise ValueError("Invalid asset ID")
        if version is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", version):
            raise ValueError("Invalid playback version")
        url = f"{self.settings.media_base_url.rstrip('/')}/v1/uploads/{asset_id}"
        if version and expires is not None:
            from llm_bawt.api_auth import playback

            return f"{url}?{playback.query(asset_id, version, expires)}"
        return f"{url}?v={version}" if version else url

    async def play(self, target: str, url: str):
        if target not in self.settings.targets:
            raise ValueError("Target is no longer allowed")
        await self._ha("POST", "services/media_player/play_media", json={
            "entity_id": target, "media_content_id": url,
            "media_content_type": "audio/wav",
        })

    async def wait_idle(self, target: str, expires_at: float):
        import time
        while time.time() < expires_at:
            state = (await self.state(target))["state"]
            if state in {"off", "idle"}:
                return
            if state in {"unavailable", "unknown"}:
                raise RuntimeError("Target is unavailable")
            # Do not replace music, buffering, or paused media.
            await asyncio.sleep(1)
        raise TimeoutError("Announcement expired waiting for an idle speaker")

    async def wait_finished(self, target: str, expected_url: str, duration: float):
        loop = asyncio.get_running_loop()
        started = None
        deadline = loop.time() + 20
        while loop.time() < deadline:
            state = await self.state(target)
            status = state["state"]
            if status in {"unknown", "unavailable"}:
                raise RuntimeError("Target became unavailable; playback outcome unknown")
            attributes = state.get("attributes", {})
            content_id = attributes.get("media_content_id")
            if status == "playing" and content_id == expected_url and started is None:
                started = loop.time()
                deadline = started + duration + 30
            if started is not None:
                if content_id and content_id != expected_url and status == "playing":
                    raise RuntimeError("Another media item replaced the announcement")
                if status in {"off", "idle"}:
                    if loop.time() - started < max(0, duration - 2):
                        raise RuntimeError("Playback ended early; completion not confirmed")
                    return
            await asyncio.sleep(0.5)
        raise TimeoutError("Playback start/completion not confirmed; announcement will not be replayed")
