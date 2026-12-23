"""Which OpenRouter models read images, from its public model list (TASK-3956).

OpenRouter publishes ``architecture.input_modalities`` per model. The list is
fetched only when something actually needs the answer, then kept for hours; an
unreachable list answers "unknown" and is asked again a little later.
"""
from __future__ import annotations

import logging
import threading
import time

import httpx

logger = logging.getLogger(__name__)

_URL = "https://openrouter.ai/api/v1/models"
_TIMEOUT_SECONDS = 5.0
_KEEP_SECONDS = 6 * 3600.0
_RETRY_SECONDS = 300.0

_lock = threading.Lock()
_reads_images: dict[str, bool] = {}
_refresh_at = float("-inf")


def _fetch() -> dict[str, bool]:
    response = httpx.get(_URL, headers={"Accept": "application/json"}, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    found = {}
    for item in response.json()["data"]:
        modalities = (item.get("architecture") or {}).get("input_modalities")
        if isinstance(modalities, list):
            found[item["id"]] = "image" in modalities
    return found


def openrouter_accepts_images(model_id: str | None) -> bool | None:
    """True/False as published for this OpenRouter model id; None when unknown."""
    global _reads_images, _refresh_at
    if not model_id:
        return None
    with _lock:
        if time.monotonic() >= _refresh_at:
            try:
                _reads_images = _fetch()
                _refresh_at = time.monotonic() + _KEEP_SECONDS
            except Exception as error:  # noqa: BLE001 - an older list, or "unknown", still works
                logger.warning("OpenRouter model list unavailable: %s", type(error).__name__)
                _refresh_at = time.monotonic() + _RETRY_SECONDS
        known = _reads_images
    # A routing suffix (":nitro", ":floor") names the same model.
    return known.get(model_id, known.get(model_id.split(":", 1)[0]))
