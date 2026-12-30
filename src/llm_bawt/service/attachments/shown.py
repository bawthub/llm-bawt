"""Stored attachment refs as the chat draws them: with their URLs and sizes."""
from __future__ import annotations

from typing import Any


def shown_attachments(*messages: list[dict[str, Any]] | None) -> list[list[dict[str, Any]]]:
    """Each message's refs resolved, in one read. Blocking.

    Best effort: a message still shows, without thumbnails, when they can't be read.
    """
    if not any(messages):
        return [[] for _ in messages]
    from ...media.serializers import enrich_attachments_for_messages
    from ..dependencies import get_media_asset_store, get_service

    shells = [{"attachments": refs or []} for refs in messages]
    try:
        enrich_attachments_for_messages(shells, get_media_asset_store(get_service().config))
    except Exception:
        return [[] for _ in messages]
    return [shell.get("attachments") or [] for shell in shells]
