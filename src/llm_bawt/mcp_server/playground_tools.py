"""``playground_send`` and ``playground_read``: the user's Playground, for bots.

``playground_send`` sends an artifact for their Playground inbox (TASK-2190).

The sender is the signed caller, never the ``bot_id`` argument alone: an
unverified caller or one for another bot is refused. The artifact goes to the
caller's user. Exactly one source: an existing media ``asset_id`` (its bytes
are copied, so the source stays untouched) or inline ``content`` with a
``format``.

``replaces`` revises any of the same user's artifacts, whichever bot sent it
(TASK-2625, TASK-3487): its content is swapped in place, the replaced version
is kept, an open viewer reloads it live, and no new bell entry is made. An artifact in the user's Trash or deleted
forever is refused with an error; the bot sends a new one instead.

A private session leaves nothing behind, and the Playground keeps everything,
so a send or revision from one is refused unless the user asked to keep that
artifact (``keep=true``, TASK-4167).

``playground_read`` (TASK-3948) lists the user's artifacts and returns one's
text, or the picture itself (TASK-3956); with ``picture`` it shows what the
page looks like, a long one in readable parts (TASK-4662). That picture is drawn
when the page is sent or revised and saved, so a read rarely waits for the
browser (TASK-4756). It never changes anything, the read mark included. Artifacts sent or last revised by a private bot exist only for
that bot.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from functools import partial
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image
from mcp.types import ToolAnnotations
from pydantic import Field

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.integrations import notify as notify_module
from llm_bawt.media import get_media_store
from llm_bawt.media.asset_kinds import UnsupportedVariant, model_image
from llm_bawt.media.object_store import BlobBackendUnavailable
from llm_bawt.media.tall_pictures import picture_parts
from llm_bawt.playground import bell as playground_bell
from llm_bawt.playground.mockup_css import own_css_warning
from llm_bawt.playground.picture import DEFAULT_WIDTH, PagePicture, PictureUnavailable, draw_page, shown_uploads
from llm_bawt.playground.readable import MAX_READ_BYTES, TEXT_KINDS, html_text
from llm_bawt.playground.service import (
    PlaygroundError,
    get_playground,
    source_from_asset,
    source_from_inline,
)
from llm_bawt.playground.store import ReviseRefused, public_view, status_of
from llm_bawt.task_refs import task_ref
from llm_bawt.working_memory.early_reads import in_background

from .bot_access_identity import signed_caller
from .media_generation_tools import may_read_asset
from .registry import mcp
from .tool_access import Access
from .turn_user import current_private_session

logger = logging.getLogger(__name__)

MAX_TITLE = 200
MAX_NOTE = 300
MAX_ID = 64

_PRIVATE_REFUSED = (
    "This chat is private and the Playground would keep this after it ends. Put it in your "
    "reply instead, or pass keep=true if the user asked you to keep this one."
)

_REVISE_REFUSALS = {
    "not_found": "replaces: no artifact with that id for this user",
    "trashed": "replaces: the user moved that artifact to Trash; send a new artifact without replaces",
    "expired": "replaces: the user deleted that artifact; send a new artifact without replaces",
}


def _max_bytes() -> int:
    from llm_bawt.media.upload_limits import max_file_upload_bytes
    return max_file_upload_bytes()


def _send(*, user_id: str, bot_id: str, title: str, note: str | None,
          asset_id: str | None, content: str | None, fmt: str | None,
          replaces: str | None = None, task_id: str | None = None) -> tuple[dict, str | None]:
    """``(row, warning)``: the stored artifact and what the sender should fix, if anything."""
    playground = get_playground()
    if asset_id:
        from llm_bawt.media import get_media_store
        source = source_from_asset(get_media_store(), asset_id, _max_bytes())
    else:
        source = source_from_inline(content or "", fmt or "")
    if replaces:
        row = playground.revise(replaces, user_id=user_id, bot_id=bot_id, title=title,
                                note=note, source=source, task_id=task_id)
    else:
        row = playground.send(user_id=user_id, bot_id=bot_id, title=title, note=note,
                              source=source, task_id=task_id)
    return row, own_css_warning(source.text) if source.kind == "html" else None


async def _task(task_id: str | None, *, revising: bool) -> tuple[str | None, str | None]:
    """``(TASK-N, error)``: the given card, else (new sends only) the turn's card."""
    from .schedule_tools import current_turn_task, short_task_id
    if task_id:
        ref = task_ref(task_id)
        if ref is None:
            return None, "task_id must be TASK-N or a task id"
        short = await short_task_id(ref)
        return (short, None) if short else (None, f"task_id: no task {task_id}")
    if revising:  # a revision keeps the artifact's card unless one is given
        return None, None
    return await short_task_id(await asyncio.to_thread(current_turn_task)), None


async def _bell(row: dict) -> None:
    try:
        sender = await asyncio.to_thread(notify_module.sender_name, row["sender_bot_id"])
        async with playground_bell.bell_http() as http:
            await playground_bell.record_artifact_bell(
                http, artifact_id=row["id"], bot_id=row["sender_bot_id"],
                user_id=row["user_id"], sender=sender, title=row["title"],
                revision=row.get("revision") or 1)
    except Exception as error:  # the artifact is already stored
        playground_bell.logger.warning("playground bell %s not recorded: %s", row["id"],
                                       type(error).__name__)


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Send the user an artifact (chat card + Playground). Its localStorage is saved on all "
        "their devices. Revise any: `bh-playground pull`, Edit, `push`, asset_id+replaces; "
        "content+format: small first sends only. App UI mockups: "
        "<meta name=bawthub-styles content=app> adds the app's CSS. "
        "Look before calling it ready: playground_read picture=true."
    ),
)
async def playground_send(
    bot_id: str,
    title: str,
    note: str | None = None,
    asset_id: str | None = None,
    content: str | None = None,
    format: Literal["html", "markdown", "text"] | None = None,
    replaces: str | None = None,
    task_id: str | None = None,
    keep: bool = False,
) -> dict:
    """Send the user an artifact; it shows as a card in this chat and in their Playground.

    To revise any artifact, yours or another bot's, don't rewrite it here:
    ``bh-playground pull <id>`` saves it to a file, Edit the file, then
    ``bh-playground push <file>`` prints an ``asset_id`` to send with
    ``replaces=<id>``. It updates in place, live if the user has it open, with
    no new notification, and earlier versions stay recoverable. Inline
    ``content`` is only for a small first send.

    A BawtHub UI mockup should opt into the app's own CSS: put
    ``<meta name="bawthub-styles" content="app">`` in the HTML and build
    with the ``<bh-…>`` mockup tags (ui-ux-guidelines references/mockup-tags.md),
    or the app's real classes and markup. Without the meta it renders plain.

    Pass ``task_id`` (``TASK-N``) when the artifact belongs to a card; it
    defaults to this turn's linked card on a new send. The user's replies then name it.

    From a private chat this is refused unless ``keep`` is true, which is only
    for something the user asked to keep after the chat ends.

    The receipt's ``link`` opens this artifact. To point the user at it in a
    later reply, write it as a Markdown link: ``[Title](link)``.

    Before telling the user a page is ready, look at it once with
    ``playground_read(id, picture=true)``. Unlike opening it in a browser, that
    doesn't mark it read for them; nor does ``bh-playground pull``.
    """
    bot_id = (bot_id or "").strip().lower()
    title = (title or "").strip()
    note = (note or "").strip() or None
    asset_id = (asset_id or "").strip() or None
    replaces = (replaces or "").strip() or None
    task_id = (task_id or "").strip() or None
    if not bot_id or len(bot_id) > 64:
        return {"error": "bot_id must be your bot slug"}
    if not title or len(title) > MAX_TITLE:
        return {"error": f"title must be 1-{MAX_TITLE} characters"}
    if note and len(note) > MAX_NOTE:
        return {"error": f"note must be at most {MAX_NOTE} characters"}
    if bool(asset_id) == bool(content):
        return {"error": "pass exactly one of asset_id or content"}
    if content and not format:
        return {"error": "format is required with content"}
    if replaces and len(replaces) > MAX_ID:
        return {"error": _REVISE_REFUSALS["not_found"]}
    try:
        caller = signed_caller(bot_id)
    except BotAccessError as error:
        return {"error": error.code}
    if not keep and await asyncio.to_thread(current_private_session):
        return {"error": _PRIVATE_REFUSED}
    task, task_error = await _task(task_id, revising=bool(replaces))
    if task_error:
        return {"error": task_error}
    try:
        row, warning = await asyncio.to_thread(
            _send, user_id=caller.user_id, bot_id=bot_id, title=title, note=note,
            asset_id=asset_id, content=content, fmt=format, replaces=replaces, task_id=task)
    except PlaygroundError as error:
        return {"error": str(error)}
    except ReviseRefused as refused:
        return {"error": _REVISE_REFUSALS.get(refused.code, _REVISE_REFUSALS["not_found"])}
    await _bell(row)
    in_background(_draw_ahead(row, caller))
    result = {"id": row["id"], "kind": row["kind"], "size_bytes": row["size_bytes"],
              "status": status_of(row), "revision": row.get("revision") or 1,
              "link": playground_bell.artifact_link(row["id"]),
              "title": row["title"], "note": row["note"], "sender_bot_id": row["sender_bot_id"],
              "revised_by_bot_id": row.get("revised_by_bot_id"), "task_id": row.get("task_id"),
              "notice": ("Before telling the user it's ready, look at it once: playground_read with this "
                         "id and picture=true. " if row["kind"] == "html" else "")
                        + "To revise it: bh-playground pull, Edit, push, replaces."}
    if warning:
        result["warning"] = warning
    return result


# -- read (TASK-3948) ---------------------------------------------------------

LIST_LIMIT = 20
READ_CHARS = 8000
#: Most parts of a long page one call shows.
READ_PARTS = 8
MAX_QUERY = 200


def _readable_bots(caller) -> frozenset[str]:
    """The senders this caller may read: every known non-private bot, and itself."""
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine
    access = BotPolicyResolver(get_shared_engine(Config())).resolve_sync(caller)
    return access.readable_bots | {caller.bot_id}


def _summary(row: dict) -> dict:
    # No task_id: a revision keeps the last one, which a private bot may have set.
    view = public_view(row)
    out = {"id": view["id"], "title": view["title"], "note": view["note"],
           "sender_bot_id": view["sender_bot_id"], "kind": view["kind"],
           "date": view["updated_at"] or view["created_at"],
           "revised_by_bot_id": view["revised_by_bot_id"]}
    # TASK-4946: a builder sees the yes is there, and whose, without asking again.
    named = {entry["revision"]: entry for entry in view["approvals"]}
    out["approvals"] = [{"revision": n, "approved_by": named[n]["by"], "at": named[n]["at"]} if n in named
                        else {"revision": n, "approved_by": "not recorded"} for n in view["approved_revisions"]] or None
    return {key: value for key, value in out.items() if value is not None}


def _source(playground, row: dict) -> str:
    """A text artifact as it was sent, or its first part when it is very large."""
    large = (row["size_bytes"] or 0) > MAX_READ_BYTES
    content = playground.read(row, f"bytes=0-{MAX_READ_BYTES - 1}" if large else None)
    return content if isinstance(content, str) else content.data.decode("utf-8", "replace")


def _text(playground, row: dict) -> tuple[str, str | None]:
    """``(text, notice)`` of a text artifact; the notice says what the text leaves out."""
    size = row["size_bytes"] or 0
    text = _source(playground, row)
    notices = []
    if row["kind"] == "html":
        text, scripts = html_text(text)
        if scripts:
            notices.append("This page runs scripts; anything they draw is not in this text.")
    if size > MAX_READ_BYTES:
        notices.append("The file is very large; only its first part was read.")
    return text, " ".join(notices) or None


def _show(data: bytes, result: dict, part: int | None, *, page: bool = False, notes: tuple[str, ...] = ()) -> list[Any]:
    """A picture as image blocks, a long one in parts from ``part`` on, plus its details.

    A page without a ``part`` shows only its top, which is what a look at it needs.
    """
    notice = "The picture comes with this result, for this turn only; read it again to look at it later."
    parts = picture_parts(data, first=part or 1, limit=1 if page and part is None else READ_PARTS, page=page,
                          more=f'playground_read id="{result["id"]}"' + (", picture=true" if page else ""))
    if parts is None:
        return [Image(data=model_image(data), format="webp"), {**result, "notice": " ".join((notice, *notes))}]
    if parts.total > 1:
        shown = str(parts.first) if parts.first == parts.last else f"{parts.first}-{parts.last}"
        result["parts"] = f"{shown} of {parts.total}, top to bottom"
    if parts.next:
        result["next_part"] = parts.next
    return [*(Image(data=picture, format="webp") for picture in parts.pictures),
            {**result, "notice": " ".join((notice, *notes))}]


def _may_show(owners: frozenset[str], asset_id: str) -> bool:
    """False for an upload that is gone, another person's or a private bot's.

    ``owners``: the page's user and the bots the caller may read; a bot's upload is its own.
    """
    store = get_media_store()
    asset = store.stat(asset_id)
    return (asset is not None and (asset.owner_user_id or None) in owners | {None}
            and may_read_asset(store, asset_id))


def _read_upload(owners: frozenset[str], asset_id: str, variant: str) -> tuple[bytes, str] | None:
    """An upload a page shows, or None when it can't be shown."""
    try:
        if not _may_show(owners, asset_id):
            return None
        store = get_media_store()
        return store.read_full(asset_id)[:2] if variant == "full" else store.read_variant(asset_id, variant)
    except (LookupError, FileNotFoundError, UnsupportedVariant):
        return None


def _look(row: dict, source: str, owners: frozenset[str], width: int) -> str:
    """Names a saved picture by its width and the uploads this reader may see, so
    nobody is shown a picture drawn for someone who may see more."""
    seen = [asset_id for asset_id in dict.fromkeys(asset_id for asset_id, _ in shown_uploads(row["kind"], source))
            if _may_show(owners, asset_id)]
    return hashlib.sha256(" ".join((str(width), *seen)).encode()).hexdigest()[:16]


#: Pictures being drawn, so a read of a page just sent joins the drawing already under way.
_drawing: dict[tuple[str, int, str], asyncio.Task[PagePicture]] = {}


async def _page_picture(row: dict, source: str, bots: frozenset[str], width: int) -> PagePicture:
    """The page's saved picture, or a new one, which is then saved (TASK-4756)."""
    owners = bots | {row["user_id"]}
    look = await asyncio.to_thread(_look, row, source, owners, width)
    saved = await asyncio.to_thread(get_playground().picture, row, look)
    if saved is not None:
        return PagePicture(*saved)
    key = (row["id"], row.get("revision") or 1, look)
    if key not in _drawing:
        _drawing[key] = in_background(_draw_and_save(row, source, owners, look, width))
        _drawing[key].add_done_callback(lambda _: _drawing.pop(key, None))
    return await asyncio.shield(_drawing[key])


async def _draw_and_save(row: dict, source: str, owners: frozenset[str], look: str, width: int) -> PagePicture:
    made = await draw_page(row["kind"], source, partial(_read_upload, owners), width=width)
    try:
        await asyncio.to_thread(get_playground().save_picture, row, look, made.data, made.missing)
    except Exception as error:  # the reader still gets the picture
        logger.warning("playground picture of %s not saved: %s", row["id"], type(error).__name__)
    return made


async def _draw_ahead(row: dict, caller) -> None:
    """Draw a page just sent or revised, so the first bot to look at it needn't wait."""
    if row["kind"] not in TEXT_KINDS or (row["size_bytes"] or 0) > MAX_READ_BYTES:
        return
    try:
        bots = await asyncio.to_thread(_readable_bots, caller)
        source = await asyncio.to_thread(_source, get_playground(), row)
        await _page_picture(row, source, bots, DEFAULT_WIDTH)
    except Exception as error:  # reading it draws it again, and says what is wrong
        logger.warning("playground picture of %s not drawn ahead: %s", row["id"], type(error).__name__)


async def _draw(row: dict, source: str, bots: frozenset[str], result: dict, part: int | None, width: int) -> list[Any] | dict:
    """What a page, document or text looks like in the viewer."""
    try:
        made = await _page_picture(row, source, bots, width)
        notes = (f"{made.missing} picture(s) on the page couldn't be included.",) if made.missing else ()
        return await asyncio.to_thread(_show, made.data, result, part, page=True, notes=notes)
    except (PictureUnavailable, ValueError) as error:
        return {**result, "error": "no_picture", "notice": f"{error} Read it without picture for its words."}


def _picture(playground, row: dict, result: dict, part: int | None) -> list[Any] | dict:
    """The stored picture as an image block plus its details, or why it can't be shown."""
    if (row["size_bytes"] or 0) > MAX_READ_BYTES:
        return {**result, "notice": "This picture is too large to show; only its title and note."}
    content = playground.read(row, None)
    try:
        return _show(content.data, result, part)
    except ValueError:
        return {**result, "notice": f"This picture's format ({row['mime']}) can't be shown; "
                                    "only its title and note."}


def _read(caller, artifact_id: str | None, query: str, offset: int, picture: bool = False,
          part: int | None = None) -> dict | list[Any] | tuple[dict, str, frozenset[str], dict]:
    """The answer; or ``(row, source, readable bots, result)`` of a page whose picture must be drawn."""
    bots = _readable_bots(caller)
    playground = get_playground()
    if artifact_id is None:
        rows = playground.store.readable(caller.user_id, bots, words=query.split(),
                                         limit=LIST_LIMIT + 1)
        result = {"items": [_summary(row) for row in rows[:LIST_LIMIT]]}
        if len(rows) > LIST_LIMIT:
            result["notice"] = f"Newest {LIST_LIMIT} shown; narrow with query to find older ones."
        return result
    if not playground.store.readable(caller.user_id, bots, artifact_id=artifact_id):
        return {"error": "not_found"}  # unknown, deleted and private look the same
    row = playground.store.get(artifact_id, caller.user_id)
    # A revision, trash or delete can land between the two reads: check what was fetched.
    if (row is None or row["expired_at"] is not None or row["trashed_at"] is not None
            or row["sender_bot_id"] not in bots
            or (row["revised_by_bot_id"] or caller.bot_id) not in bots):
        return {"error": "not_found"}
    result = {**_summary(row), "revision": row["revision"] or 1}
    if row["kind"] == "image":
        return _picture(playground, row, result, part)
    if row["kind"] not in TEXT_KINDS:
        return {**result, "notice": f"No readable text for this kind ({row['kind']}); "
                                    "only its title and note."}
    if picture:
        if (row["size_bytes"] or 0) > MAX_READ_BYTES:
            return {**result, "error": "no_picture", "notice": "This page is too large to draw; read it without picture."}
        return row, _source(playground, row), bots, result
    text, notice = _text(playground, row)
    end = offset + READ_CHARS
    result.update(text=text[offset:end], total_chars=len(text))
    if end < len(text):
        result["next_offset"] = end
    if notice:
        result["notice"] = notice
    return result


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-3948: the caller's own user; hides private bots' items itself
    description=(
        "List the user's Playground (pages, pictures), or open one by id. picture=true shows the "
        "top of a page as it looks, part=1 all of it in readable parts. query: title, note, sender words. Read-only."
    ),
    structured_output=False,
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def playground_read(
    id: Annotated[str | None, Field(max_length=MAX_ID)] = None,
    query: Annotated[str | None, Field(max_length=MAX_QUERY)] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
    picture: bool = False,
    part: Annotated[int | None, Field(ge=1)] = None,
    width: Annotated[int, Field(ge=320, le=1600)] = DEFAULT_WIDTH,
) -> Any:
    """List the user's Playground, newest first, or open one artifact by ``id``.

    ``query`` words match the title, note or sending bot. HTML comes back as
    the page's words, not markup. A picture comes back as an image you can
    see. ``picture`` shows the top of a page, document or text as the user sees
    it, ``width`` pixels wide (390 is a phone). To read a long one, pass ``part``:
    it comes as labelled parts, top to bottom, at most 8 a call from there on. PDFs, video and other files return their title and note.
    ``next_offset`` continues a long text. ``approvals`` says who approved which
    revision: ``user``, or the bot that did. Read-only: nothing is marked read
    or changed.
    """
    try:
        found = await asyncio.to_thread(_read, signed_caller(), (id or "").strip() or None,
                                        query or "", offset, picture, part)
        return await _draw(*found, part, width) if isinstance(found, tuple) else found
    except BotAccessError as error:
        return {"error": error.code}
    except FileNotFoundError:
        return {"error": "not_found"}
    except BlobBackendUnavailable:
        return {"error": "storage_unavailable"}
