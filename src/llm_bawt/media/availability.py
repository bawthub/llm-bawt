"""Which media providers have the API key they need (TASK-3682).

Grok (xAI) and OpenAI generate with the operator's own API key. A provider
without its key is off: Studio says why, and bots don't get ``generate_image``
when no image provider has one. Keys are read per call, so connecting one
turns the provider on without a restart.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from llm_bawt.settings_locations import MODELS_SETTINGS

from .clients import media_provider_registry
from .clients.base import resolve_media_api_key

logger = logging.getLogger(__name__)

#: Where an operator adds a provider key.
KEY_SETTINGS_LABEL = MODELS_SETTINGS


#: Shown while the GPU service that renders local video can't be reached.
LOCAL_VIDEO_OFF = "Needs a computer with a supported GPU, and its local video service isn't running."


@dataclass(frozen=True)
class ProviderKey:
    """The stored connection a bring-your-own-key provider needs."""

    connection_id: str
    connection_label: str
    env_vars: tuple[str, ...] = ()
    config_attr: str | None = None


PROVIDER_KEYS: dict[str, ProviderKey] = {
    "grok": ProviderKey("xai", "xAI", ("XAI_API_KEY", "LLM_BAWT_XAI_API_KEY"), "XAI_API_KEY"),
    "openai": ProviderKey("openai-api", "OpenAI API", ("OPENAI_API_KEY",)),
}


def _lookup_key(key: ProviderKey) -> bool | None:
    """True/False when the key is confirmed present/missing; None when the lookup failed.

    ``resolve_media_api_key`` folds a failed lookup into "no key", which
    would switch media off on a keyed tenant during a credential-store
    outage. Store-only providers are read directly so the two stay distinct.
    """
    from ..providers.connection_secrets import ConnectionUnavailable  # noqa: PLC0415 — keep media imports light
    from ..providers.api_key import STORE_ONLY_PROVIDERS, resolve_stored_api_key  # noqa: PLC0415
    from ..utils.config import Config  # noqa: PLC0415

    if key.connection_id not in STORE_ONLY_PROVIDERS:
        return bool(resolve_media_api_key(None, key.connection_id, key.env_vars, config_attr=key.config_attr))
    try:
        return bool(resolve_stored_api_key(Config(), key.connection_id))
    except ConnectionUnavailable as error:
        if error.code == "store_unavailable":
            return None
        return False  # disconnected or unreadable: the operator has to reconnect it
    except Exception as error:  # noqa: BLE001 — unknown, not missing
        logger.warning("Media key lookup for %s failed (%s)", key.connection_id, type(error).__name__)
        return None


def provider_configured(provider: str) -> bool:
    """Whether a provider may run: it needs no key, has one, or the lookup failed.

    A failed lookup counts as on, so a brief store outage never hides a
    keyed provider; the generation itself then reports the real error.
    """
    key = PROVIDER_KEYS.get(media_provider_registry.canonical_provider(provider))
    if key is None:
        return True
    return _lookup_key(key) is not False


def unavailable_reason(provider: str) -> str | None:
    """Why a provider is off, in plain words, or None when it can run."""
    if provider_configured(provider):
        return None
    key = PROVIDER_KEYS[media_provider_registry.canonical_provider(provider)]
    return f"Needs an {key.connection_label} key. Add one in {KEY_SETTINGS_LABEL}."


def configured_providers(media_type: str) -> list[str]:
    """Providers that can generate ``media_type`` right now, registry order."""
    return [cap.provider for cap in media_provider_registry.list_capabilities(media_type)
            if provider_configured(cap.provider)]


def connected_since(media_type: str) -> float | None:
    """When the first of the connected ``media_type`` providers was connected (Unix seconds).

    None when there is none; 0 when one runs without a stored connection, so
    nothing says since when.
    """
    from ..providers.base import CredentialStore  # noqa: PLC0415 — keep media imports light
    from ..utils.config import Config  # noqa: PLC0415
    from ..utils.timestamps import parse_timestamp  # noqa: PLC0415

    store, times = CredentialStore(Config()), []
    for provider in configured_providers(media_type):
        key = PROVIDER_KEYS.get(media_provider_registry.canonical_provider(provider))
        record = store.load(key.connection_id) if key else None
        times.append(parse_timestamp(record.connected_at) or 0.0 if record else 0.0)
    return min(times, default=None)


def no_provider_reason(media_type: str) -> str:
    """The reason given when no provider of ``media_type`` has its key."""
    labels = " or ".join(f"an {PROVIDER_KEYS[cap.provider].connection_label} key"
                         for cap in media_provider_registry.list_capabilities(media_type)
                         if cap.provider in PROVIDER_KEYS)
    return f"{media_type.capitalize()} generation needs {labels}. Add one in {KEY_SETTINGS_LABEL}."
