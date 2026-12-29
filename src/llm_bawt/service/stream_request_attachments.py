"""Attachment preparation for streaming chat requests.

Extracted from :mod:`chat_streaming` so the streaming coordinator owns turn
orchestration rather than object-store and multimodal decoding details.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from ..media import MediaAssetNotFound, get_media_store
from ..media.asset_kinds import VARIANT_MIME, is_tall, picture_shape
from ..media.tall_pictures import MAX_MESSAGE_PICTURES, MAX_PARTS, Parts, picture_parts
from .chat_message_text import message_content_text
from ..sessions.private_attachments import placeholder


def has_user_turn(user_prompt: str, user_attachments: list, attachments_to_persist: list) -> bool:
    """TASK-425: text or any resolved attachment makes a real user turn."""
    return bool(user_prompt) or bool(user_attachments) or bool(attachments_to_persist)


def _upload_inline(media_store: Any, data: str, **upload: Any) -> Any:
    return media_store.upload(raw_bytes=base64.b64decode(data, validate=False), **upload)


async def prepare_stream_request_attachments(
    request: Any,
    *,
    user_id: str,
    log: Any,
    private: bool = False,
) -> tuple[str, list[dict], list[dict], Any | None]:
    """Return prompt, LLM image bytes, durable refs, and the media store.

    Only the trailing user message is examined. Legacy inline data URLs are
    passed to the model and best-effort uploaded; asset IDs are resolved to
    preview bytes while retaining their canonical durable references.

    ``private`` (TASK-3360): the bot is tagged private, so inline images are
    never uploaded and history keeps only a placeholder; ``file`` parts are
    dropped unread by the caller (see :mod:`private_attachments`).
    """
    user_prompt = ""
    user_attachments: list[dict] = []
    attachments_to_persist: list[dict] = []
    try:
        media_store = get_media_store()
    except Exception as exc:
        media_store = None
        log.error(
            "MediaStore unavailable — attachments disabled for this turn: %s",
            exc,
        )

    for message in reversed(request.messages):
        if message.role != "user":
            continue

        user_prompt = message_content_text(message.content) or ""
        if isinstance(message.content, list):
            for part in message.content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if not url.startswith("data:"):
                        continue
                    try:
                        header, data = url.split(",", 1)
                        mime = header.split(":")[1].split(";")[0]
                    except Exception:
                        continue
                    user_attachments.append({"mimeType": mime, "content": data, **(
                        {"filename": str(part["filename"])} if part.get("filename") else {})})
                    if private:
                        attachments_to_persist.append(placeholder(
                            "image", part.get("filename"), mime, len(data) * 3 // 4))
                        continue
                    try:
                        if media_store is None:
                            raise RuntimeError("MediaStore unavailable")
                        asset = await asyncio.to_thread(
                            _upload_inline, media_store, data,
                            original_mime=mime,
                            source="chat_upload",
                            owner_user_id=user_id,
                            for_bot=getattr(request, "bot_id", None),
                        )
                        attachments_to_persist.append(
                            {"asset_id": asset.id, "kind": "image"}
                        )
                    except Exception as exc:
                        log.warning(
                            "TASK-225: failed to auto-upload legacy inline image: %s",
                            exc,
                        )

        requested_ids = list(getattr(message, "attachment_ids", None) or [])
        inline, refs = await resolve_attachment_ids(requested_ids, media_store, log=log)
        user_attachments.extend(inline)
        attachments_to_persist.extend(refs)
        break

    return user_prompt, user_attachments, attachments_to_persist, media_store


def _part_entries(parts: Parts) -> list[dict]:
    # ``continues`` marks every entry after a picture's first, so callers can
    # still count pictures (picture_count). The agent's file copy is the whole original.
    return [{"mimeType": VARIANT_MIME, "content": base64.b64encode(data).decode("ascii"), "skip_save": True,
             **({"continues": True} if index else {})} for index, data in enumerate(parts.pictures)]


def _share(images: int, long_ones: int, limit: int) -> int:
    """How many parts each long picture gets when the message holds ``images`` others."""
    return max(1, min(MAX_PARTS, (limit - images) // long_ones))


async def split_inline_pictures(images: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(images, originals)``: inline pictures with the long ones in parts (TASK-4662).

    ``originals`` are the whole pictures that were split, for an agent's files.
    Entries resolved from the media store are already in parts and stay as they are.
    """
    def split() -> tuple[list[dict], list[dict]]:
        long_ones = {}
        for index, image in enumerate(images):
            if image.get("skip_save"):
                continue
            try:
                raw = base64.b64decode(image["content"])
                if is_tall(*picture_shape(raw)):
                    long_ones[index] = raw
            except Exception:  # not a picture we can read: it goes to the model as it is
                continue
        if not long_ones:
            return images, []
        limit = _share(len(images) - len(long_ones), len(long_ones), MAX_MESSAGE_PICTURES)
        out, originals = [], []
        for index, image in enumerate(images):
            parts = picture_parts(long_ones[index], limit=limit) if index in long_ones else None
            if parts:
                out += _part_entries(parts)
                originals.append({k: image[k] for k in ("mimeType", "content", "filename") if k in image})
            else:
                out.append(image)
        return out, originals

    return await asyncio.to_thread(split) if images else (images, [])


def _long_original(media_store: Any, asset_id: str, meta: Any) -> bytes | None:
    """The full-size bytes of a stored long picture; None for any other."""
    if meta is None or not is_tall(getattr(meta, "width", None), getattr(meta, "height", None),
                                   getattr(meta, "original_mime_type", None)):
        return None
    return media_store.read_variant(asset_id, "original")[0]


async def resolve_attachment_ids(
    asset_ids: list[str],
    media_store: Any | None,
    *,
    log: Any,
    max_pictures: int = MAX_MESSAGE_PICTURES,
) -> tuple[list[dict], list[dict]]:
    """Resolve media asset IDs to LLM image bytes and durable refs.

    Images become ``{mimeType, content}`` (the preview rendition, falling back
    to the original) plus ``{asset_id, kind: "image"}``; other kinds become
    refs only. An unresolvable ID is logged and skipped.

    A long picture becomes several entries, its parts in order (TASK-4662),
    sharing what ``max_pictures`` leaves after the others.
    """
    singles, refs, long_ones = await _resolve(asset_ids, media_store, log=log)
    if not long_ones:
        return singles, refs
    limit = _share(len(singles) - len(long_ones), len(long_ones), max_pictures)
    images: list[dict] = []
    for index, single in enumerate(singles):
        parts = None
        if index in long_ones:
            asset_id, raw, mime = long_ones[index]
            parts = await asyncio.to_thread(
                picture_parts, raw, limit=limit, mime=mime, more=f'attachment_get ref="{asset_id}"')
        images += _part_entries(parts) if parts else [single]
    return images, refs


async def _resolve(
    asset_ids: list[str],
    media_store: Any | None,
    *,
    log: Any,
) -> tuple[list[dict], list[dict], dict[int, tuple[str, bytes, str | None]]]:
    """One whole entry per image, the refs, and the long ones' originals by entry index."""
    long_ones: dict[int, tuple[str, bytes, str | None]] = {}
    user_attachments: list[dict] = []
    attachments_to_persist: list[dict] = []
    requested_ids = list(asset_ids or [])
    for asset_id in requested_ids:
        if not isinstance(asset_id, str) or not asset_id.strip():
            continue
        asset_id = asset_id.strip()
        if media_store is None:
            log.error(
                "TASK-225: dropping attachment_id %s — MediaStore unavailable",
                asset_id,
            )
            # TASK-3368: keep the ref; an agent's file list names it unavailable.
            attachments_to_persist.append({"asset_id": asset_id, "kind": "file"})
            continue
        # TASK-847: non-image assets (PDF, log, zip, …) are persisted as
        # refs but never inlined — there is no preview rendition and
        # vision input only takes images. Agent backends still learn
        # about them through the attachment manifest built in
        # turn_stream_worker (curlable + public URLs).
        try:
            meta = await asyncio.to_thread(media_store.stat, asset_id)
        except Exception as exc:
            log.warning("TASK-847: stat failed for attachment_id=%s: %s", asset_id, exc)
            meta = None
        if meta is not None and getattr(meta, "kind", "image") != "image":
            attachments_to_persist.append({"asset_id": asset_id, "kind": meta.kind})
            continue
        try:
            data_url = await asyncio.to_thread(
                media_store.read_preview_as_data_url, asset_id
            )
        except MediaAssetNotFound:
            log.warning(
                "TASK-225: attachment_id not found in media_assets: %s",
                asset_id,
            )
            continue
        except FileNotFoundError as exc:
            log.warning(
                "TASK-225: preview blob missing for asset_id=%s, "
                "falling back to original: %s",
                asset_id,
                exc,
            )
            try:
                data_url = await asyncio.to_thread(
                    media_store.read_original_as_data_url, asset_id
                )
            except Exception as fallback_exc:
                log.error(
                    "TASK-225: original fallback also failed for "
                    "asset_id=%s: %s",
                    asset_id,
                    fallback_exc,
                )
                attachments_to_persist.append({"asset_id": asset_id, "kind": "image"})
                continue
        except Exception as exc:
            log.warning(
                "TASK-225: MediaStore.read_preview failed for asset_id=%s: %s",
                asset_id,
                exc,
            )
            # TASK-3368: the original may still be readable for an agent's files.
            attachments_to_persist.append({"asset_id": asset_id, "kind": "image"})
            continue

        try:
            header, payload = data_url.split(",", 1)
            mime = header.split(":")[1].split(";")[0]
        except Exception:
            continue
        try:
            raw = await asyncio.to_thread(_long_original, media_store, asset_id, meta)
        except Exception as exc:
            log.warning("TASK-4662: long picture %s goes as its small preview: %s", asset_id, exc)
            raw = None
        if raw is not None:
            long_ones[len(user_attachments)] = (asset_id, raw, meta.original_mime_type)
        # TASK-3368: the agent's file copy is the original (agent_turn_files).
        user_attachments.append({"mimeType": mime, "content": payload, "skip_save": True})
        attachments_to_persist.append({"asset_id": asset_id, "kind": "image"})
    return user_attachments, attachments_to_persist, long_ones
