"""What OpenRouter publishes about its models: image input and thinking.

OpenRouter's public model list carries ``architecture.input_modalities``
(TASK-3956) and a ``reasoning`` object (TASK-4080) per model. The list is
fetched only when something actually needs the answer, then kept for hours; an
unreachable list answers "unknown" and is asked again a little later.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import NamedTuple

import httpx

logger = logging.getLogger(__name__)

_URL = "https://openrouter.ai/api/v1/models"
_TIMEOUT_SECONDS = 5.0
_KEEP_SECONDS = 6 * 3600.0
_RETRY_SECONDS = 300.0
#: Lightest first.
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class PublishedModel(NamedTuple):
    reads_images: bool | None = None
    lightest_effort: str | None = None


_lock = threading.Lock()
_models: dict[str, PublishedModel] = {}
_refresh_at = float("-inf")


def _lightest(reasoning: object) -> str | None:
    """The least thinking a model can be asked for; None when there is nothing to ask."""
    if not isinstance(reasoning, dict):
        return None
    efforts = reasoning.get("supported_efforts") or ()
    if not reasoning.get("mandatory"):
        # An empty list means the model only switches thinking on or off.
        if not efforts or "none" in efforts:
            return "none"
    return next((effort for effort in _EFFORTS if effort in efforts), None)


def _fetch() -> dict[str, PublishedModel]:
    response = httpx.get(_URL, headers={"Accept": "application/json"}, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    found = {}
    for item in response.json()["data"]:
        modalities = (item.get("architecture") or {}).get("input_modalities")
        found[item["id"]] = PublishedModel(
            reads_images="image" in modalities if isinstance(modalities, list) else None,
            lightest_effort=_lightest(item.get("reasoning")))
    return found


def _published(model_id: str | None) -> PublishedModel:
    global _models, _refresh_at
    if not model_id:
        return PublishedModel()
    with _lock:
        if time.monotonic() >= _refresh_at:
            try:
                _models = _fetch()
                _refresh_at = time.monotonic() + _KEEP_SECONDS
            except Exception as error:  # noqa: BLE001 - an older list, or "unknown", still works
                logger.warning("OpenRouter model list unavailable: %s", type(error).__name__)
                _refresh_at = time.monotonic() + _RETRY_SECONDS
        known = _models
    # A routing suffix (":nitro", ":floor") names the same model.
    return known.get(model_id) or known.get(model_id.split(":", 1)[0]) or PublishedModel()


def openrouter_accepts_images(model_id: str | None) -> bool | None:
    """True/False as published for this OpenRouter model id; None when unknown."""
    return _published(model_id).reads_images


def job_effort(model_definition: dict, chosen: str | None) -> str | None:
    """The thinking effort for a background job: the owner's choice, else the lightest.

    Many OpenRouter models think hard unless told not to, and spend a small
    job's whole output cap before writing any text (TASK-4080). Only OpenRouter
    publishes what each model accepts, so other providers keep their default.
    """
    if chosen or model_definition.get("access_vendor") != "openrouter":
        return chosen
    return _published(model_definition.get("upstream_model_id")
                      or model_definition.get("model_id")).lightest_effort
