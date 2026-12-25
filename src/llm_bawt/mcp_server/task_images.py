"""Image attachments for the task MCP tools (TASK-1526).

BawtHub stores a task's images as ``imageUrls``: origin-relative paths the
card renders and the agent prompt turns into fetchable links. A bot names an
image by chat upload id (``ma_…``) or by any URL form of an upload; every
chat upload is stored as ``/api/chat/uploads/<id>``, the form BawtHub's own
upload proxy and ``proxifyUploadUrl`` produce. Images already uploaded through
BawtHub's task UI (``/api/uploads/serve/…``) are kept as they are.

An update never sends the whole array: it sends ``imageUrlsAdd`` and
``imageUrlsRemove``, which BawtHub applies to the list it holds under the task
row lock, so an image another writer adds meanwhile is kept. An older BawtHub
ignores those fields; the tool sees that in the returned list and says so.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlsplit

from llm_bawt.media.asset_kinds import IMAGE_KIND, kind_by_name
from llm_bawt.media.serializers import PUBLIC_UPLOADS_PREFIX, public_origin

from ..memory.storage import get_storage

logger = logging.getLogger(__name__)

_ASSET_ID = re.compile(r"ma_[0-9A-Z]{26}")
_UPLOAD_PATH = re.compile(rf"(?:/v1/uploads|{re.escape(PUBLIC_UPLOADS_PREFIX)})/({_ASSET_ID.pattern})(?:/[a-z]+)?/?")
_TASK_UPLOAD_PREFIX = "/api/uploads/serve/"
#: BawtHub's own public domain: absolute links to it are stored origin-relative.
_PRODUCT_DOMAIN = "bawthub.com"
#: The product's own hosts without a domain: its compose service name for the
#: llm-bawt API (``http://app:8642``) and loopback. Any other bare name is refused.
_SERVICE_HOSTS = frozenset({"app", "localhost", "127.0.0.1"})


class ImageRefError(ValueError):
    """A reference that names no usable upload."""


def _first_party(host: str) -> bool:
    """BawtHub's public domain, this install's public origin, or a product service host.

    A link on any other host is someone else's page, even when its path looks
    like an upload, so it is refused rather than mapped to one of ours. A
    self-hosted install's own links use its public origin (TASK-2140).
    """
    host = host.lower()
    own = (urlsplit(public_origin()).hostname or "").lower()
    return (host in _SERVICE_HOSTS or host == _PRODUCT_DOMAIN or host.endswith(f".{_PRODUCT_DOMAIN}")
            or (bool(own) and host == own))


def parse_image_ref(ref: Any) -> tuple[str | None, str]:
    """``(asset_id, stored_url)`` for one reference; ``asset_id`` is None for a task-UI upload.

    Raises ImageRefError for anything that is not an upload id or upload URL.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ImageRefError("image reference must be a non-empty string")
    value = ref.strip()
    if _ASSET_ID.fullmatch(value):
        return value, f"{PUBLIC_UPLOADS_PREFIX}/{value}"
    parts = urlsplit(value)
    if parts.scheme not in ("", "http", "https") or (parts.scheme and not parts.netloc):
        raise ImageRefError(f"not an upload id or upload URL: {ref!r}")
    if parts.netloc and not _first_party(parts.hostname or ""):
        raise ImageRefError(f"not a BawtHub upload URL: {ref!r}")
    match = _UPLOAD_PATH.fullmatch(parts.path)
    if match:
        asset_id = match.group(1)
        return asset_id, f"{PUBLIC_UPLOADS_PREFIX}/{asset_id}"
    if parts.path.startswith(_TASK_UPLOAD_PREFIX) and ".." not in parts.path:
        return None, parts.path
    raise ImageRefError(f"not an upload id or upload URL: {ref!r}")


def _key(url: str) -> str:
    """Compare stored entries by upload, so a legacy absolute form matches its id."""
    try:
        return parse_image_ref(url)[1]
    except ImageRefError:
        return url


def _lookup_assets(asset_ids: list[str]) -> dict[str, dict[str, Any]]:
    from llm_bawt.media import MediaRegistryUnavailable, get_media_store

    db = get_media_store().db
    if db is None:
        raise MediaRegistryUnavailable()
    return {row["id"]: row for row in db.get_many(asset_ids)}


async def resolve_image_refs(refs: Iterable[Any]) -> list[str]:
    """Stored URLs for refs being attached; every chat upload must exist and be an image."""
    parsed = [parse_image_ref(ref) for ref in refs]
    asset_ids = _unique(asset_id for asset_id, _ in parsed if asset_id)
    if asset_ids:
        rows = await asyncio.to_thread(_lookup_assets, asset_ids)
        unknown = [asset_id for asset_id in asset_ids if asset_id not in rows]
        if unknown:
            raise ImageRefError(f"unknown upload id(s): {unknown}")
        not_images = [asset_id for asset_id in asset_ids
                      if kind_by_name(rows[asset_id].get("kind")) is not IMAGE_KIND]
        if not_images:
            raise ImageRefError(f"not image uploads: {not_images}")
    return _unique(url for _, url in parsed)


@dataclass(frozen=True)
class ImageEdit:
    """What to send BawtHub: stored URLs to append and stored entries to drop.

    ``add`` and ``remove`` carry the whole request, whatever the earlier read
    showed: BawtHub applies them to the locked list, where adding a present
    URL or removing an absent one changes nothing. ``fresh`` is the adds that
    read didn't hold, for reporting only.
    """

    add: list[str]
    remove: list[str]
    fresh: list[str]

    def body(self) -> dict[str, list[str]]:
        return {key: urls for key, urls in (("imageUrlsAdd", self.add), ("imageUrlsRemove", self.remove)) if urls}

    def landed(self, task: Any) -> bool:
        """True when the returned task holds every add and none of the removes."""
        urls = task.get("imageUrls") if isinstance(task, dict) else None
        if not isinstance(urls, list):
            return False
        return all(url in urls for url in self.add) and not any(url in urls for url in self.remove)


def plan_image_edit(current: list[str], add: list[str], remove: Iterable[Any]) -> ImageEdit | None:
    """The edit for ``add`` and ``remove``; None only when neither names anything.

    ``current`` is an earlier read of the list. It never trims the request:
    another writer can change the list after that read, so an add the read
    already held, or a remove it didn't, is still sent (TASK-1526 replacement
    review). The read only supplies the stored spellings BawtHub must match.

    ``add`` holds stored URLs (``resolve_image_refs``). An upload the read held
    in another spelling (a legacy absolute URL) has that entry removed, so the
    list ends with one canonical entry, not two. ``remove`` may name an upload
    in any form, or repeat an entry exactly as stored; removing an upload that
    no longer exists is allowed. It sends the canonical spelling, the string as
    given, and every entry the read held for that upload. An upload named in
    both is removed.
    """
    remove_refs = [ref for ref in remove if isinstance(ref, str) and ref.strip()]
    dropped = {_key(ref) for ref in remove_refs}
    new = _unique(url for url in add if _key(url) not in dropped)
    added = {_key(url) for url in new}
    gone = [
        *(_key(ref) for ref in remove_refs),
        *(ref.strip() for ref in remove_refs),
        *(url for url in current if _key(url) in dropped),
        # Another spelling of an upload being added: replaced by the canonical one.
        *(url for url in current if _key(url) in added and url not in new),
    ]
    if not new and not gone:
        return None
    had = {_key(url) for url in current}
    return ImageEdit(add=new, remove=_unique(gone), fresh=[url for url in new if _key(url) not in had])


def _trigger_attachments(bot_id: str, message_id: str) -> list[dict[str, Any]]:
    backend = get_storage().get_backend(bot_id)
    return backend.get_attachments_for_message_ids([message_id]).get(message_id, [])


async def turn_image_urls() -> list[str]:
    """Stored URLs of the images on the signed turn's triggering message.

    The turn comes only from the signed capability, never from arguments.
    Uploads that were deleted since, or aren't images, are skipped.
    Raises TaskTurnContextError without a trusted turn.
    """
    from .task_association import current_task_turn_context

    context = current_task_turn_context()
    refs = await asyncio.to_thread(_trigger_attachments, context.bot_id, context.trigger_message_id)
    asset_ids = _unique(ref["asset_id"] for ref in refs
                        if isinstance(ref, dict) and isinstance(ref.get("asset_id"), str)
                        and _ASSET_ID.fullmatch(ref["asset_id"]))
    if not asset_ids:
        return []
    rows = await asyncio.to_thread(_lookup_assets, asset_ids)
    return [f"{PUBLIC_UPLOADS_PREFIX}/{asset_id}" for asset_id in asset_ids
            if asset_id in rows and kind_by_name(rows[asset_id].get("kind")) is IMAGE_KIND]


async def linked_turn_images(associate: bool, attach: bool) -> tuple[list[str], str | None]:
    """``(urls, error)`` for auto-attaching the linked turn's images (TASK-1526).

    Nothing when the turn isn't being linked or the caller opted out. A lookup
    failure never blocks the task write; it comes back as ``error``. Without a
    trusted turn the association itself reports that, so no error here.
    """
    if not (associate and attach):
        return [], None
    from llm_bawt.task_turn_context import TaskTurnContextError

    try:
        return await turn_image_urls(), None
    except TaskTurnContextError:
        return [], None
    except Exception as error:  # noqa: BLE001 - reported, the task write goes on
        logger.warning("turn image lookup failed: %s", error)
        return [], f"could not read this turn's images: {error}"


def newly_added(urls: Iterable[str], before: Iterable[str]) -> list[str]:
    """The ``urls`` that weren't already in ``before`` (compared by upload)."""
    had = {_key(url) for url in before}
    return [url for url in urls if _key(url) not in had]


#: Said when the PATCH came back without the edit: a BawtHub release older than TASK-1526.
UNSUPPORTED = "BawtHub doesn't support image edits on update yet; the images were not changed"


async def image_edit(read_task, task_id: str, add_refs: list[Any] | None,
                     remove_refs: list[Any] | None, turn_urls: Iterable[str] = ()) -> ImageEdit | None:
    """The image edit for one update, or None when nothing is added or removed.

    ``turn_urls`` are already-checked stored URLs from the linked turn.
    ``read_task`` is the task GET; its list only supplies stored spellings and
    what counts as newly attached. BawtHub applies the edit to the locked row,
    so a list that moves after this read is neither overwritten nor allowed to
    cancel part of the edit.
    """
    add = [*await resolve_image_refs(add_refs or []), *turn_urls]
    current = _image_urls(await read_task(task_id))
    return plan_image_edit(current, add, remove_refs or [])


#: What an image is for on the card (TASK-2494); an image without one is Unsorted.
IMAGE_ROLES = ("requirement", "result", "history")
#: BawtHub's caption limit.
MAX_IMAGE_CAPTION = 200
#: Said when the PATCH came back without labels: a BawtHub release older than TASK-2494.
LABELS_UNSUPPORTED = "BawtHub doesn't support image roles or captions yet; they were not changed"


def image_label_set(role_urls: Iterable[str], role: str | None,
                    captions: dict[Any, Any] | None, current: Iterable[str] = ()) -> dict[str, dict[str, str]]:
    """BawtHub's ``imageLabelsSet``: ``role`` for each stored URL in ``role_urls``,
    plus ``captions`` keyed by any reference to an image on the task.

    Keys are the exact ``imageUrls`` entries BawtHub labels. ``role_urls`` are
    this edit's adds, stored in canonical form. A caption for an image already
    on the task (``current``, an earlier read) uses the entry as it is stored,
    so a legacy absolute spelling is labelled in place, not unlinked. An empty
    caption clears it. Raises ImageRefError for a bad role or caption.
    """
    if role is not None and role not in IMAGE_ROLES:
        raise ImageRefError(f"image_role must be one of {', '.join(IMAGE_ROLES)}")
    adding = list(role_urls)
    labels: dict[str, dict[str, str]] = {url: {"role": role} for url in adding} if role else {}
    current = list(current)
    for ref, caption in (captions or {}).items():
        if not isinstance(caption, str) or len(caption.strip()) > MAX_IMAGE_CAPTION:
            raise ImageRefError(f"caption for {ref!r} must be text of at most {MAX_IMAGE_CAPTION} characters")
        labels.setdefault(_label_key(ref, adding, current), {})["caption"] = caption.strip()
    return labels


def _label_key(ref: Any, adding: list[str], current: list[str]) -> str:
    """The ``imageUrls`` entry a caption reference names."""
    exact = ref.strip() if isinstance(ref, str) else ref
    if exact in current:
        # An upload this edit re-adds is stored canonically; its old spelling goes.
        return _key(exact) if _key(exact) in adding else exact
    key = parse_image_ref(ref)[1]
    if key in adding:
        return key
    return next((url for url in current if _key(url) == key), key)


def stored_urls(refs: Iterable[Any]) -> list[str]:
    """The stored URL each reference names, in order; a non-upload entry stays as given."""
    return _unique(_key(ref.strip()) for ref in refs if isinstance(ref, str) and ref.strip())


def _image_urls(task: Any) -> list[str]:
    urls = task.get("imageUrls") if isinstance(task, dict) else None
    if not isinstance(urls, list):
        raise ImageRefError("the task API returned no imageUrls for this task")
    return [url for url in urls if isinstance(url, str)]


#: A task read's image list, for callers that resolve references against it.
current_image_urls = _image_urls


def _unique(urls: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(urls))
