"""Playground REST (TASK-2190, mailbox model TASK-2195).

Like the other owner routes, BawtHub proxies these with
the signed-in user as ``user``. Every route is scoped to that user. Listing
returns metadata only. Opening marks an artifact read and mints a view token
for its content; it can be reopened any time until it is deleted forever.
Archive, Trash and read state are ``/state`` actions; only ``/delete`` (from
Trash) and the trash purge remove content.

HTML is returned as plain text (BawtHub renders it in a sandboxed ``srcdoc``
frame), and every content response except PDF carries ``CSP: sandbox`` and
``nosniff`` so nothing executes in the app origin if opened directly.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Body, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field

from ...playground.service import get_playground, trash_days
from ...playground.store import OpenRefused, SaveRefused, public_view
from ..dependencies import get_service
from .bot_visibility import current_view
from .sessions import _resolve_user

router = APIRouter(prefix="/v1/playground", tags=["Playground"])
logger = logging.getLogger(__name__)

_TEXT_KINDS = {"html", "markdown", "text"}
_NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def _playground():
    try:
        return get_playground(get_service().config)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="playground unavailable") from exc


def _row_or_404(playground, artifact_id: str, user_id: str) -> dict:
    row = playground.store.get(artifact_id, user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="not_found")
    current_view().require(row["sender_bot_id"], "not_found")
    return row


@router.get("")
def list_artifacts(
    user: str | None = Query(None),
    bot: str | None = Query(None, max_length=64),
    status: str | None = Query(None, pattern="^(unopened|expired)$"),
    view: str | None = Query(None, pattern="^(inbox|archive|trash|all)$"),
    q: str | None = Query(None, max_length=200),
    limit: int = Query(200, ge=1, le=1000),
    selection: bool = Query(False),
):
    """Default view is the Inbox, so unread counts from it follow the Inbox."""
    user_id = _resolve_user(user)
    playground = _playground()
    filters = dict(bot_id=bot, status=status, view=view, query=(q or "").strip() or None)
    rows = playground.store.list(user_id, **filters, limit=limit)
    extra = {}
    if selection:
        matches = rows if len(rows) < limit else playground.store.list(user_id, **filters, limit=None, selection=True)
        extra = {"matching_ids": [r["id"] for r in matches],
                 "unread": sum(r["opened_at"] is None for r in matches)}
    return {
        **extra,
        "items": [public_view(row) for row in rows],
        "senders": playground.store.senders(user_id),
        "trash_days": trash_days(get_service().config),
    }


@router.get("/{artifact_id}")
def get_artifact(artifact_id: str, user: str | None = Query(None)):
    user_id = _resolve_user(user)
    return public_view(_row_or_404(_playground(), artifact_id, user_id))


@router.post("/{artifact_id}/open")
def open_artifact(artifact_id: str, user: str | None = Query(None)):
    """Open or reopen: marks it read and mints a view token. Deleted forever: 410."""
    user_id = _resolve_user(user)
    playground = _playground()
    if playground.store.get(artifact_id, user_id) is not None:
        _row_or_404(playground, artifact_id, user_id)
    try:
        row, token = playground.open(artifact_id, user_id)
    except OpenRefused as refused:
        raise HTTPException(status_code=404 if refused.code == "not_found" else 410,
                            detail=refused.code) from None
    return {
        "artifact": public_view(row),
        "token": token,
        "content_path": f"/v1/playground/{artifact_id}/content?token={quote(token)}",
    }


@router.get("/{artifact_id}/content")
def artifact_content(
    artifact_id: str,
    token: str = Query(..., min_length=1, max_length=128),
    version: int | None = Query(None, ge=1),
    user: str | None = Query(None),
    range_header: str | None = Header(None, alias="Range"),
):
    """The viewer's content; ``version`` shows an earlier revision (TASK-3487 history)."""
    user_id = _resolve_user(user)
    playground = _playground()
    row = _row_or_404(playground, artifact_id, user_id)
    if row["expired_at"] is not None:
        raise HTTPException(status_code=410, detail="expired")
    if playground.store.viewable(artifact_id, user_id, token) is None:
        raise HTTPException(status_code=403, detail="invalid_token")
    if version is not None and version != (row.get("revision") or 1):
        row = playground.store.version(artifact_id, user_id, version)
        if row is None:
            raise HTTPException(status_code=404, detail="no_such_revision")
    headers = dict(_NO_STORE)
    if row["mime"] != "application/pdf":
        headers["Content-Security-Policy"] = "sandbox"
    headers["X-Playground-Kind"] = row["kind"]
    try:
        content = playground.read(row, range_header)
    except FileNotFoundError:
        raise HTTPException(status_code=410, detail="expired") from None
    except ValueError:
        raise HTTPException(status_code=416, detail="bad_range") from None
    if isinstance(content, str):
        return Response(content=content.encode("utf-8"), headers=headers,
                        media_type="text/plain; charset=utf-8")
    mime = "text/plain; charset=utf-8" if row["kind"] in _TEXT_KINDS else row["mime"]
    disposition = "attachment" if row["kind"] == "file" else "inline"
    if row.get("filename"):
        disposition += f"; filename*=UTF-8''{quote(row['filename'])}"
    headers["Content-Disposition"] = disposition
    headers["Accept-Ranges"] = "bytes"
    status = 200
    if content.partial:
        status = 206
        headers["Content-Range"] = f"bytes {content.start}-{content.end}/{content.total_size}"
    return Response(content=content.data, status_code=status, headers=headers, media_type=mime)


@router.get("/{artifact_id}/source")
def artifact_source(
    artifact_id: str,
    revision: int | None = Query(None, ge=1),
    user: str | None = Query(None),
):
    """The full content of the current or an earlier revision, for a bot to edit (TASK-3487).

    Unlike ``/open`` it never marks the artifact read and needs no view token.
    ``X-Playground-Revision`` names the revision served. Deleted forever: 410.
    """
    user_id = _resolve_user(user)
    playground = _playground()
    row = _row_or_404(playground, artifact_id, user_id)
    if row["expired_at"] is not None:
        raise HTTPException(status_code=410, detail="expired")
    current = row.get("revision") or 1
    if revision is not None and revision != current:
        row = playground.store.version(artifact_id, user_id, revision)
        if row is None:
            raise HTTPException(status_code=404, detail="no_such_revision")
    headers = {**_NO_STORE, "Content-Security-Policy": "sandbox",
               "X-Playground-Kind": row["kind"], "X-Playground-Revision": str(revision or current)}
    if row.get("filename"):
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(row['filename'])}"
    try:
        content = playground.read(row, None)
    except FileNotFoundError:
        raise HTTPException(status_code=410, detail="expired") from None
    data = content.encode("utf-8") if isinstance(content, str) else content.data
    mime = "text/plain; charset=utf-8" if row["kind"] in _TEXT_KINDS else row["mime"]
    return Response(content=data, headers=headers, media_type=mime)


@router.get("/{artifact_id}/versions")
def artifact_versions(artifact_id: str, user: str | None = Query(None)):
    """Earlier revisions (oldest first) with who made each; read one with ``/source?revision=``."""
    user_id = _resolve_user(user)
    items = _playground().store.versions(artifact_id, user_id)
    if items is None:
        raise HTTPException(status_code=404, detail="not_found")
    for item in items:
        if isinstance(item["created_at"], datetime):
            item["created_at"] = item["created_at"].isoformat()
    return {"items": items}


@router.get("/{artifact_id}/saved")
def artifact_saved(artifact_id: str, user: str | None = Query(None)):
    """What the page saved for itself (TASK-4926)."""
    user_id = _resolve_user(user)
    playground = _playground()
    if _row_or_404(playground, artifact_id, user_id)["expired_at"] is not None:
        raise HTTPException(status_code=410, detail="expired")
    version, data = playground.store.saved(artifact_id)
    return {"version": version, "data": data}


#: A bigger save goes out without its content, and open windows read it instead.
MAX_SAVED_CHARS_IN_EVENT = 64_000


class SavedBatch(BaseModel):
    seq: int = Field(ge=1)
    changes: dict[str, str | None] = Field(min_length=1)


@router.post("/{artifact_id}/saved")
async def save_artifact_data(
    artifact_id: str,
    client: str = Body(..., min_length=1, max_length=64),
    batches: list[SavedBatch] = Body(..., min_length=1, max_length=100),
    user: str | None = Query(None),
):
    """Save some of the page's keys (null removes one) and tell the user's other windows.

    ``client`` names the window that saved, which skips its own frame. It numbers
    its batches and may send one again: one that already landed is skipped.
    """
    user_id = _resolve_user(user)

    def save() -> tuple[int, dict[str, str | None]]:
        playground = _playground()
        _row_or_404(playground, artifact_id, user_id)
        return playground.store.save(artifact_id, user_id, client, [(b.seq, b.changes) for b in batches])

    try:
        version, changes = await asyncio.to_thread(save)
    except SaveRefused as refused:
        raise HTTPException(status_code={"not_found": 404, "expired": 410, "too_big": 413}[refused.code],
                            detail=refused.code) from None
    if not changes:
        return {"version": version}
    size = sum(len(key) + len(value or "") for key, value in changes.items())
    subscriber = get_service()._redis_subscriber
    if subscriber is not None:
        # Best effort: a window that misses it reads the page's data on its next resync.
        await subscriber.publish_user_rows_event(user_id, {
            "_type": "playground_saved", "user_id": user_id, "id": artifact_id, "version": version,
            "client": client, "changes": changes if size <= MAX_SAVED_CHARS_IN_EVENT else None})
    return {"version": version}


PREVIEW_TEXT_CHARS = {"text": 1200, "markdown": 1200, "html": 200_000}
PREVIEW_IMAGE_BYTES = 8 * 1024 * 1024


@router.get("/{artifact_id}/preview")
def artifact_preview(artifact_id: str, user: str | None = Query(None)):
    """A chat-card preview (TASK-2195); it does not mark the artifact read.

    Images up to ``PREVIEW_IMAGE_BYTES``; html/markdown/text truncated. Other
    kinds have no preview (415); deleted forever is 410. Same sandbox headers
    as content.
    """
    user_id = _resolve_user(user)
    playground = _playground()
    row = _row_or_404(playground, artifact_id, user_id)
    if row["expired_at"] is not None:
        raise HTTPException(status_code=410, detail="expired")
    kind = row["kind"]
    if kind not in _TEXT_KINDS and not (kind == "image" and row["size_bytes"] <= PREVIEW_IMAGE_BYTES):
        raise HTTPException(status_code=415, detail="no_preview")
    headers = {**_NO_STORE, "Content-Security-Policy": "sandbox", "X-Playground-Kind": kind}
    try:
        content = playground.read(row, None)
    except FileNotFoundError:
        raise HTTPException(status_code=410, detail="expired") from None
    if kind in _TEXT_KINDS:
        text = content if isinstance(content, str) else content.data.decode("utf-8", "replace")
        return Response(content=text[:PREVIEW_TEXT_CHARS[kind]].encode("utf-8"), headers=headers,
                        media_type="text/plain; charset=utf-8")
    return Response(content=content.data, headers=headers, media_type=row["mime"])


@router.post("/{artifact_id}/close")
def close_artifact(artifact_id: str, user: str | None = Query(None)):
    """Closing the viewer keeps the artifact (TASK-2195); kept for old clients."""
    user_id = _resolve_user(user)
    return public_view(_row_or_404(_playground(), artifact_id, user_id))


@router.post("/batch")
def batch(
    background: BackgroundTasks,
    view: str = Body(...),
    action: str = Body(...),
    ids: list[str] = Body(..., min_length=1),
    user: str | None = Query(None),
):
    allowed = {
        "inbox": {"read", "unread", "archive", "trash"},
        "archive": {"read", "unread", "unarchive", "trash"},
        "trash": {"restore", "delete"},
    }
    if action not in allowed.get(view, ()) or len(set(ids)) != len(ids):
        raise HTTPException(status_code=400, detail="invalid_selection")
    playground = _playground()
    if not playground.batch(_resolve_user(user), view, ids, action):
        raise HTTPException(status_code=409, detail="selection_changed")
    if action == "trash":
        background.add_task(playground.bells.run)
    return {"count": len(ids)}


@router.post("/{artifact_id}/state")
def set_state(
    artifact_id: str,
    background: BackgroundTasks,
    action: str = Body(..., embed=True, pattern="^(read|unread|archive|unarchive|trash|restore)$"),
    user: str | None = Query(None),
):
    """Mailbox actions: read/unread, archive/unarchive, trash/restore."""
    user_id = _resolve_user(user)
    playground = _playground()
    row = playground.store.set_state(artifact_id, user_id, action)
    if row is None:
        raise HTTPException(status_code=404, detail="not_found")
    if action == "trash":  # the only way to a deletion, so its bell entry goes here
        background.add_task(playground.bells.run)
    return public_view(row)


@router.post("/{artifact_id}/approve")
def approve(
    artifact_id: str,
    revision: int = Body(..., embed=True, ge=1),
    approved_by: str | None = Body(None, embed=True, min_length=1, max_length=64),
    correct: bool = Body(False, embed=True),
    user: str | None = Query(None),
):
    """Record the approval of one revision, by ``user`` or a bot's slug; approving it again is a no-op."""
    try:
        row = _playground().store.approve(artifact_id, _resolve_user(user), revision,
                                          by=approved_by, correct=correct)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if row is None:
        raise HTTPException(status_code=404, detail="not_found")
    return public_view(row)


@router.post("/{artifact_id}/delete")
def delete_forever(artifact_id: str, user: str | None = Query(None)):
    """Delete forever, only from Trash: content and blob go, a tombstone stays."""
    user_id = _resolve_user(user)
    playground = _playground()
    row = _row_or_404(playground, artifact_id, user_id)
    if row["expired_at"] is not None:
        return public_view(row)
    expired = playground.expire(artifact_id, user_id, in_trash=True)
    if expired is None:
        raise HTTPException(status_code=404, detail="not_found")
    if expired["expired_at"] is None:  # not (or no longer) in Trash
        raise HTTPException(status_code=409, detail="not_in_trash")
    return public_view(expired)
