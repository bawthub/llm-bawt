"""Keep a chat's Ollama model loaded through a short break (TASK-4723).

Ollama unloads a model five minutes after its last request, and the prompt it
had already read goes with it. Without a graphics card, reading that prompt
again takes minutes. The Anthropic surface that agent bots use takes no time
per request, but a time set once holds until the model unloads, so an empty
request after the turn sets it for both surfaces. Ollama still unloads the model when another one needs the
room.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ...providers.ollama import ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY, access_server
from .routes import _tagged

logger = logging.getLogger(__name__)

KEEP_LOADED_MINUTES = 30
#: Seconds left just after a reply when the server uses Ollama's own five
#: minutes. Anything else is a time someone chose (or ours) and stays.
_DEFAULT_LEFT = (240, 310)
_TIMEOUT = 10.0


def keep_loaded(root: str, headers: dict[str, str], model: str) -> bool:
    """Extend ``model``'s time on the server; False when there was nothing to extend."""
    response = httpx.get(f"{root}/api/ps", headers=headers, timeout=_TIMEOUT)
    response.raise_for_status()
    # Cloud models are never listed, and an unloaded one must not be loaded again.
    running = next((item for item in response.json().get("models") or []
                    if _tagged(str(item.get("name") or "")) == _tagged(model)), None)
    if running is None:
        return False
    # The server's own clock: it may be another computer.
    now = parsedate_to_datetime(response.headers["date"])
    left = (datetime.fromisoformat(running["expires_at"]) - now).total_seconds()
    if not _DEFAULT_LEFT[0] <= left <= _DEFAULT_LEFT[1]:
        return False
    # ``shift`` false matches any loaded copy; the default can force a reload.
    httpx.post(f"{root}/api/generate", headers=headers, timeout=_TIMEOUT, json={
        "model": model, "keep_alive": f"{KEEP_LOADED_MINUTES}m", "shift": False, "stream": False,
    }).raise_for_status()
    return True


def _run(config: Any, access_key: str, model: str) -> None:
    try:
        root, headers = access_server(config, access_key)
        if keep_loaded(root, headers, model):
            logger.info("Ollama keeps %s loaded for %d minutes", model, KEEP_LOADED_MINUTES)
    except Exception as exc:  # noqa: BLE001 — only the next reply's speed depends on this
        logger.debug("could not keep %s loaded: %s", model, exc)


def after_turn(llm_bawt: Any) -> None:
    """Extend the turn's model in the background when Ollama served it."""
    from ..model_failure import turn_route

    route = turn_route(llm_bawt)
    key, model = route.get("access_path"), route.get("upstream_model_id")
    if model and (route.get("engine_kind") == "ollama" or key in (ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY)):
        threading.Thread(target=_run, args=(llm_bawt.config, key, model),
                         name="ollama-keep-loaded", daemon=True).start()
