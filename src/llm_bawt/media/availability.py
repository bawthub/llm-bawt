"""Which media providers have the API key they need (TASK-3682).

Grok (xAI) and OpenAI generate with the operator's own API key. A provider
without its key is off: Studio says why, and bots don't get ``generate_image``
when no image provider has one. Keys are read per call, so connecting one
turns the provider on without a restart.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_bawt.settings_locations import MODELS_SETTINGS

from .clients import media_provider_registry
from .clients.base import resolve_media_api_key

#: Where an operator adds a provider key.
KEY_SETTINGS_LABEL = MODELS_SETTINGS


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


def provider_configured(provider: str) -> bool:
    """Whether a provider has its key; providers without one (local) are always on."""
    key = PROVIDER_KEYS.get(media_provider_registry.canonical_provider(provider))
    if key is None:
        return True
    return bool(resolve_media_api_key(None, key.connection_id, key.env_vars, config_attr=key.config_attr))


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


def no_image_provider_reason() -> str:
    """The reason given when no image provider has a key."""
    labels = " or ".join(f"an {key.connection_label} key" for key in PROVIDER_KEYS.values())
    return f"Image generation needs {labels}. Add one in {KEY_SETTINGS_LABEL}."
