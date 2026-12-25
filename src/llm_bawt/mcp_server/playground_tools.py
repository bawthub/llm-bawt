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
text, or the picture itself (TASK-3956). It never changes anything, the read
mark included. Artifacts sent or last revised by a private bot exist only for
that bot.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image
from mcp.types import ToolAnnotations
from pydantic import Field

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.integrations import notify as notify_module
from llm_bawt.media.asset_kinds import model_image
from llm_bawt.media.object_store import BlobBackendUnavailable
from llm_bawt.playground import bell as playground_bell
from llm_bawt.playground.mockup_css import own_css_warning
from llm_bawt.playground.readable import MAX_READ_BYTES, TEXT_KINDS, html_text
from llm_bawt.playground.service import (
    PlaygroundError,
    get_playground,
    source_from_asset,
    source_from_inline,
)
from llm_bawt.playground.store import ReviseRefused, public_view, status_of
from llm_bawt.task_refs import task_ref

from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access
from .turn_user import current_private_session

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
    from llm_bawt.service.routes.uploads import max_file_upload_bytes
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
        "Send the user an artifact (chat card + Playground). Revise any artifact by "
        "`bh-playground pull`, Edit, `push`, then asset_id+replaces; content+format only for "
        "a small first send. App UI mockups: put <meta name=bawthub-styles content=app> in "
        "the HTML for the app's CSS. Don't open/screenshot one you sent."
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

    Don't open or screenshot an artifact you sent: opening marks it read for
    the user, and the chat card is the delivery. ``bh-playground pull`` doesn't.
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
    result = {"id": row["id"], "kind": row["kind"], "size_bytes": row["size_bytes"],
              "status": status_of(row), "revision": row.get("revision") or 1,
              "link": playground_bell.artifact_link(row["id"]),
              "title": row["title"], "note": row["note"], "sender_bot_id": row["sender_bot_id"],
              "revised_by_bot_id": row.get("revised_by_bot_id"), "task_id": row.get("task_id"),
              "notice": "Don't open or screenshot an artifact you sent; the chat card is the "
                        "delivery. To revise it: bh-playground pull, Edit, push, replaces."}
    if warning:
        result["warning"] = warning
    return result


# -- read (TASK-3948) ---------------------------------------------------------

LIST_LIMIT = 20
READ_CHARS = 8000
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
    return {key: value for key, value in out.items() if value is not None}


def _text(playground, row: dict) -> tuple[str, str | None]:
    """``(text, notice)`` of a text artifact; the notice says what the text leaves out."""
    size = row["size_bytes"] or 0
    content = playground.read(row, f"bytes=0-{MAX_READ_BYTES - 1}" if size > MAX_READ_BYTES else None)
    text = content if isinstance(content, str) else content.data.decode("utf-8", "replace")
    notices = []
    if row["kind"] == "html":
        text, scripts = html_text(text)
        if scripts:
            notices.append("This page runs scripts; anything they draw is not in this text.")
    if size > MAX_READ_BYTES:
        notices.append("The file is very large; only its first part was read.")
    return text, " ".join(notices) or None


def _picture(playground, row: dict, result: dict) -> list[Any] | dict:
    """The stored picture as an image block plus its details, or why it can't be shown."""
    if (row["size_bytes"] or 0) > MAX_READ_BYTES:
        return {**result, "notice": "This picture is too large to show; only its title and note."}
    content = playground.read(row, None)
    try:
        data = model_image(content.data)
    except ValueError:
        return {**result, "notice": f"This picture's format ({row['mime']}) can't be shown; "
                                    "only its title and note."}
    return [Image(data=data, format="webp"),
            {**result, "notice": "The picture comes with this result, for this turn only; "
                                 "read it again to look at it later."}]


def _read(caller, artifact_id: str | None, query: str, offset: int) -> dict | list[Any]:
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
        return _picture(playground, row, result)
    if row["kind"] not in TEXT_KINDS:
        return {**result, "notice": f"No readable text for this kind ({row['kind']}); "
                                    "only its title and note."}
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
        "List the user's Playground (pages, pictures), or open one by id (text or picture). "
        "query: title, note, sender words. Read-only."
    ),
    structured_output=False,
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def playground_read(
    id: Annotated[str | None, Field(max_length=MAX_ID)] = None,
    query: Annotated[str | None, Field(max_length=MAX_QUERY)] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
) -> Any:
    """List the user's Playground, newest first, or open one artifact by ``id``.

    ``query`` words match the title, note or sending bot. HTML comes back as
    the page's words, not markup. A picture comes back as an image you can
    see. PDFs, video and other files return their title and note.
    ``next_offset`` continues a long text. Read-only: nothing is marked read
    or changed.
    """
    try:
        return await asyncio.to_thread(_read, signed_caller(), (id or "").strip() or None,
                                       query or "", offset)
    except BotAccessError as error:
        return {"error": error.code}
    except FileNotFoundError:
        return {"error": "not_found"}
    except BlobBackendUnavailable:
        return {"error": "storage_unavailable"}
