"""Whether a bot's live call runs inside a game (TASK-5194).

The window a game's helper opened says which game when it connects its call, and
the voice server lists that with the call. The ``vrchat`` tool exists only for
the bot on such a call, and only while it lasts.

Asked at every tool listing, so the answer is shared for a moment, and a voice
server that doesn't answer is left alone for a while: no turn waits on it.
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)

VRCHAT = "vrchat"
TIMEOUT_SECONDS = 0.5
FRESH_SECONDS = 1.0
RETRY_SECONDS = 30.0

_lock = threading.Lock()
_calls: frozenset[tuple[str, str, str]] = frozenset()
_ask_again_at = 0.0


def _read_calls() -> frozenset[tuple[str, str, str]]:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from llm_bawt.bawthub_auth import service_auth
    from llm_bawt.service_urls import web_url

    response = httpx.get(web_url() + "/api/v1/internal/voice/sessions", headers={"X-Agent-Cron": "game-call"},
                         verify=shared_tls(), timeout=TIMEOUT_SECONDS, auth=service_auth())
    response.raise_for_status()
    return frozenset(
        (call["game"], (call.get("user_id") or "").lower(), (call.get("bot_id") or "").lower())
        for call in response.json()["sessions"] if call.get("game"))


def on_call_in(game: str, user_id: str | None, bot_id: str | None) -> bool:
    """Whether the user's bot is on a call inside ``game`` now. Never raises. Blocking."""
    global _calls, _ask_again_at
    if not user_id or not bot_id:
        return False
    with _lock:
        if time.monotonic() >= _ask_again_at:
            try:
                _calls, wait = _read_calls(), FRESH_SECONDS
            except Exception as error:
                log.warning("calls in games could not be read: %s", type(error).__name__)
                _calls, wait = frozenset(), RETRY_SECONDS
            _ask_again_at = time.monotonic() + wait
        return (game, user_id.lower(), bot_id.lower()) in _calls


def tools_now(user_id: str | None, bot_id: str | None) -> frozenset[str]:
    """The games' tools this bot should be offered now; each is named after its game. Blocking."""
    return frozenset({VRCHAT}) if on_call_in(VRCHAT, user_id, bot_id) else frozenset()
