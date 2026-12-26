"""What OpenRouter publishes about models: image input, thinking, reply limit and list prices.

OpenRouter's public model list carries ``architecture.input_modalities``
(TASK-3956), a ``reasoning`` object (TASK-4080), ``pricing`` (TASK-4295) and
``top_provider.max_completion_tokens`` (TASK-4311) per model. The list is
fetched only when something actually needs the answer, then kept for hours; an
unreachable list answers "unknown" and is asked again a little later.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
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
    #: Thinking levels the model accepts, lightest first; ``none`` is off.
    #: Empty when there is nothing to choose, None when the model isn't listed.
    efforts: tuple[str, ...] | None = None
    #: USD per million tokens, in the catalog's ``pricing`` shape.
    rates: dict | None = None
    #: Longest reply, thinking included, the model's main provider allows.
    max_output: int | None = None


#: Providers whose own API bills the prices OpenRouter lists for their models.
_LIST_PRICED_VENDORS = ("anthropic", "openai")
#: Providers with their own API, by the name OpenRouter lists their models under.
_MAKERS = {"anthropic": "anthropic", "openai": "openai", "xai": "x-ai",
           "zai": "z-ai", "moonshot": "moonshotai", "kimi": "moonshotai"}
_RATE_KEYS = {
    "prompt": "input", "completion": "output", "input_cache_read": "cache_read",
    "input_cache_write": "cache_write", "input_cache_write_1h": "cache_write_1h",
}

_lock = threading.Lock()
_models: dict[str, PublishedModel] = {}
_refresh_at = float("-inf")


def _efforts(reasoning: object) -> tuple[str, ...]:
    """The thinking levels a model accepts, lightest first."""
    if not isinstance(reasoning, dict):
        return ()
    accepted = reasoning.get("supported_efforts") or ()
    if not accepted and not reasoning.get("mandatory"):
        # An empty list means the model only switches thinking on or off.
        return ("none",)
    return tuple(effort for effort in _EFFORTS if effort in accepted)


def _rates(pricing: object) -> dict | None:
    """Published USD-per-token prices as USD per million, with any long-prompt tiers."""
    if not isinstance(pricing, dict):
        return None
    rates: dict = {}
    for published, key in _RATE_KEYS.items():
        try:
            price = Decimal(str(pricing[published])) * 1_000_000
        except (KeyError, InvalidOperation):
            continue
        if price.is_finite() and price >= 0:
            rates[key] = float(price)
    if "input" not in rates or "output" not in rates:
        return None
    tiers = [{**(_rates({**pricing, **tier, "overrides": None}) or {}), "above": tier["min_prompt_tokens"]}
             for tier in pricing.get("overrides") or ()
             if isinstance(tier, dict) and isinstance(tier.get("min_prompt_tokens"), int)]
    return {**rates, "tiers": tiers} if tiers else rates


def _fetch() -> dict[str, PublishedModel]:
    response = httpx.get(_URL, headers={"Accept": "application/json"}, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    found = {}
    for item in response.json()["data"]:
        modalities = (item.get("architecture") or {}).get("input_modalities")
        found[item["id"]] = PublishedModel(
            reads_images="image" in modalities if isinstance(modalities, list) else None,
            efforts=_efforts(item.get("reasoning")),
            rates=_rates(item.get("pricing")),
            max_output=(item.get("top_provider") or {}).get("max_completion_tokens") or None)
    return found


def _known() -> dict[str, PublishedModel]:
    """The list, fetched first when it is due."""
    global _models, _refresh_at
    with _lock:
        if time.monotonic() >= _refresh_at:
            try:
                _models = _fetch()
                _refresh_at = time.monotonic() + _KEEP_SECONDS
            except Exception as error:  # noqa: BLE001 - an older list, or "unknown", still works
                logger.warning("OpenRouter model list unavailable: %s", type(error).__name__)
                _refresh_at = time.monotonic() + _RETRY_SECONDS
        return _models


def _find(known: dict[str, PublishedModel], model_id: str) -> PublishedModel:
    # A routing suffix (":nitro", ":floor") names the same model.
    return known.get(model_id) or known.get(model_id.split(":", 1)[0]) or PublishedModel()


def _published(model_id: str | None) -> PublishedModel:
    return _find(_known(), model_id) if model_id else PublishedModel()


def published_max_output(model_id: str | None) -> int | None:
    """The longest reply OpenRouter lists for this model id; None when unknown.

    Asked on every reply, so it reads only the list already held and refreshes
    it off-thread.
    """
    if not model_id:
        return None
    _warm()
    return _find(_models, model_id).max_output


def openrouter_accepts_images(model_id: str | None) -> bool | None:
    """True/False as published for this OpenRouter model id; None when unknown."""
    return _published(model_id).reads_images


def _plain(model_id: str) -> str:
    """One spelling for a provider's own id and OpenRouter's: ``sonnet-5-6[1m]`` is ``sonnet-5.6``."""
    return re.sub(r"\[[^\]]*\]$", "", model_id.lower()).replace(".", "-")


def _list_priced(vendor: object, auth_mechanism: object) -> bool:
    return vendor in _LIST_PRICED_VENDORS and auth_mechanism == "api-key"


def _warm() -> None:
    """Fetch the list off-thread when it is due."""
    if time.monotonic() >= _refresh_at and not _lock.locked():
        threading.Thread(target=_known, name="published-models", daemon=True).start()


def warm_list_rates(vendor: object, auth_mechanism: object) -> None:
    """Fetch the list off-thread when a price will need it, so no reply waits for it."""
    if _list_priced(vendor, auth_mechanism):
        _warm()


def warm_published_models(access_paths: Iterable[tuple[object, object]]) -> None:
    """At startup, for these (vendor, auth mechanism) pairs: hold the list before a turn needs it."""
    if any(vendor == "openrouter" or vendor in _MAKERS for vendor, _auth in access_paths):
        _warm()


def list_rates(vendor: object, auth_mechanism: object, model_id: str | None) -> dict | None:
    """What the provider's own metered API charges for a model, or None when not published.

    Anthropic and OpenAI answer with token counts and never a dollar cost. A
    subscription or another vendor's key is not priced here. Reads only the list
    already held and refreshes it off-thread, so no reply or transaction waits.
    """
    if not model_id or not _list_priced(vendor, auth_mechanism):
        return None
    warm_list_rates(vendor, auth_mechanism)
    return _named(str(vendor), model_id).rates


def _named(maker: str, model_id: str) -> PublishedModel:
    """The listed model a provider's own API calls *model_id*, from the list already held."""
    wanted = _plain(f"{maker}/{model_id}")
    by_name = {_plain(key): model for key, model in _models.items()}
    # A dated snapshot ("-20250929", "-2025-09-29") is its model.
    return (by_name.get(wanted) or by_name.get(re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2}|latest)$", "", wanted))
            or PublishedModel())


def published_efforts(vendor: object, model_id: str | None) -> tuple[str, ...] | None:
    """The thinking levels a model accepts on *vendor*'s API, lightest first; None when unknown.

    Asked on every reply, so it reads only the list already held and refreshes
    it off-thread.
    """
    if not model_id or not (vendor == "openrouter" or vendor in _MAKERS):
        return None
    _warm()
    if vendor == "openrouter":
        return _find(_models, model_id).efforts
    return _named(_MAKERS[str(vendor)], model_id).efforts


def job_effort(model_definition: dict, chosen: str | None) -> str | None:
    """The thinking effort for a background job: the owner's choice, else the lightest.

    Many OpenRouter models think hard unless told not to, and spend a small
    job's whole output cap before writing any text (TASK-4080). Only OpenRouter
    publishes what each model accepts, so other providers keep their default.
    """
    if chosen or model_definition.get("access_vendor") != "openrouter":
        return chosen
    efforts = _published(model_definition.get("upstream_model_id") or model_definition.get("model_id")).efforts
    return efforts[0] if efforts else None
