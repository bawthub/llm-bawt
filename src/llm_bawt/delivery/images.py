"""Images on a bot-to-bot message (TASK-3620).

A sender names media asset IDs; the delivery carries them as the user
message's ``attachment_ids``, so the recipient's turn resolves them exactly
like a chat upload (real image parts for the model, refs in history).

The send receipt also says when the recipient's model may not read images.
No catalog column records vision support, so the answer comes from an
endpoint's ``serving_config.image_input`` when set, else OpenRouter's published
model list for its endpoints, else the model vendor.
"""

from __future__ import annotations

from typing import Any

from agent_bridge.steer_contract import MAX_STEER_IMAGES

from ..shared.openrouter_models import openrouter_accepts_images
from ..steer_capabilities import IMAGES

MAX_IMAGES = 8

# Vendors whose current chat models all accept image input.
_VISION_VENDORS = frozenset({"anthropic", "openai", "xai"})


class ImageRefError(ValueError):
    """An asset ID that can't be sent as an image."""


def clean_asset_ids(asset_ids: list[str] | None) -> list[str]:
    """Strip, drop blanks and duplicates, keep order; cap the count."""
    seen: list[str] = []
    for raw in asset_ids or []:
        value = str(raw or "").strip()
        if value and value not in seen:
            seen.append(value)
    if len(seen) > MAX_IMAGES:
        raise ImageRefError(f"at most {MAX_IMAGES} images per message")
    return seen


def require_images(asset_ids: list[str], media_store: Any) -> None:
    """Refuse IDs that don't name a stored image, so the sender knows now."""
    for asset_id in asset_ids:
        meta = media_store.stat(asset_id)
        if meta is None:
            raise ImageRefError(f"image {asset_id} not found (pass the ma_… asset_id)")
        if getattr(meta, "kind", "image") != "image":
            raise ImageRefError(f"{asset_id} is a {meta.kind}, not an image")


def accepts_images(config: Any, bot: Any) -> bool | None:
    """True/False when known for the bot's model endpoint; None when unknown."""
    endpoint_id = getattr(bot, "endpoint_id", None)
    ensure = getattr(config, "ensure_model_catalog", None)
    if endpoint_id is None or not callable(ensure):
        return None
    try:
        endpoint = ensure().resolve_endpoint(endpoint_id, harness=getattr(bot, "harness", None))
    except Exception:
        return None
    return endpoint_accepts_images(endpoint)


def endpoint_accepts_images(endpoint: Any) -> bool | None:
    """True/False when known for a model catalog endpoint; None when unknown."""
    override = (endpoint.serving_config or {}).get("image_input")
    if isinstance(override, bool):
        return override
    access = getattr(endpoint, "access_path", None)
    if getattr(access, "vendor", None) == "openrouter":
        published = openrouter_accepts_images(endpoint.upstream_model_id)
        if published is not None:
            return published
    return True if endpoint.model.vendor in _VISION_VENDORS else None


def definition_accepts_images(definition: dict[str, Any]) -> bool | None:
    """The same answer for a chat client's resolved model definition."""
    override = definition.get("image_input")
    if isinstance(override, bool):
        return override
    if definition.get("type") == "agent_backend":
        return False  # a local model reads images only when its serving_config says so
    vendor = definition.get("access_vendor")
    if vendor == "openrouter":
        return openrouter_accepts_images(definition.get("upstream_model_id"))
    return True if vendor in _VISION_VENDORS else None


def image_warning(target: str, accepts: bool | None) -> str | None:
    if accepts is True:
        return None
    if accepts is False:
        return f"{target}'s model can't read images; it gets only the text."
    return (f"Can't confirm {target}'s model reads images; if it can't, it gets "
            "only the text. Describe what matters in the message too.")


def steer_takes_attachments(payload: dict, caps: frozenset[str]) -> bool:
    """Whether a run with ``caps`` can be handed all this message carries."""
    ids = payload_steer_attachment_ids(payload)
    return ids is not None and (not ids or IMAGES in caps)


def payload_steer_attachment_ids(payload: dict) -> list[str] | None:
    """Stored asset IDs a queued steer carries, [] for plain text, or None when
    the message holds inline media, or more than a steer can carry (TASK-3718)."""
    ids = _attachment_ids(payload)
    return None if ids is not None and len(ids) > MAX_STEER_IMAGES else ids


def _attachment_ids(payload: dict) -> list[str] | None:
    for message in reversed(payload.get("messages") or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "file") for part in content
        ):
            return None
        ids = message.get("attachment_ids") or payload.get("attachment_ids") or []
        return [str(i) for i in ids] if isinstance(ids, list) else None
    ids = payload.get("attachment_ids") or []
    return [str(i) for i in ids] if isinstance(ids, list) else None
