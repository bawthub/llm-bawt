"""The ``playground_artifacts`` table: artifacts bots send the user (TASK-2190).

A row is the artifact's metadata plus its content: either inline text
(``inline_content``) or a blob in the media object store under
``playground/<id>``. Playground owns that blob outright. It is never keyed by
content hash, so deleting it can't touch a chat attachment holding the same
bytes.

Mail-style lifecycle (TASK-2195). ``opened_at`` is the read flag: opening
sets it and keeps the artifact; mark-unread clears it. ``archived_at`` hides
a row from the Inbox; ``trashed_at`` moves it to Trash, where it can be
restored. Only "delete forever" or the trash purge removes the content, which
sets ``expired_at`` and leaves a content-gone tombstone row. The blob key
stays set until the blob is really gone, so a failed delete is retried.

Revisions (TASK-2625). The sender can replace a live artifact's content in
place. ``revision`` counts versions (NULL on older rows means 1) and
``updated_at`` is when the last revision landed (the modified time). A
revision adds no new bell, but it marks the artifact unread again (TASK-3487)
and brings an archived one back to the Inbox (TASK-4547), so the user sees
there is something new. Lists sort by the modified time, falling back to
``created_at``. Approving the latest revision archives the artifact.

History (TASK-3487). Any bot may revise the user's artifact; the original
sender stays and ``revised_by_bot_id`` names the last reviser. Each revision
first copies the replaced content into ``playground_versions``, so earlier
versions stay readable until the artifact is deleted forever. Then their
blobs go to ``playground_retired_blobs`` and the sweep deletes them after a
grace period.

Pictures (TASK-4756). What a revision looks like, drawn once for the bots that
read it, is a blob recorded in ``playground_retired_blobs`` from the start,
with the day it may go; a revision or a deletion brings that day forward.

Saves (TASK-4926). What an HTML page keeps for itself, one ``playground_saves``
row per artifact: string keys and values, like a browser's ``localStorage``.
Revisions share it; it goes when the artifact is deleted forever.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.engine import Engine

from ..media.assets import _encode_crockford
from ..utils.commit_wake import notify_in_transaction

logger = logging.getLogger(__name__)

TABLE_NAME = "playground_artifacts"
BLOB_PREFIX = "playground/"
KINDS = ("image", "video", "audio", "pdf", "html", "markdown", "text", "file")

metadata = MetaData()
artifacts = Table(
    TABLE_NAME,
    metadata,
    Column("id", String(40), primary_key=True),
    Column("user_id", String(128), nullable=False),
    Column("sender_bot_id", String(64), nullable=False),
    Column("title", String(200), nullable=False),
    Column("note", String(300)),
    Column("kind", String(16), nullable=False),
    Column("mime", String(200), nullable=False),
    Column("filename", String(255)),
    Column("size_bytes", BigInteger, nullable=False),
    Column("blob_key", String(80)),
    Column("inline_content", Text),
    #: The view token itself, despite its older name: every open hands out the
    #: same one, so no window cancels another's link (TASK-4731).
    Column("view_token_hash", String(64)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("opened_at", DateTime(timezone=True)),
    Column("expired_at", DateTime(timezone=True)),
    Column("archived_at", DateTime(timezone=True)),
    Column("trashed_at", DateTime(timezone=True)),
    Column("revision", Integer),
    Column("updated_at", DateTime(timezone=True)),
    Column("revised_by_bot_id", String(64)),
    #: The card this artifact belongs to, ``TASK-N`` (TASK-3631); null when none.
    Column("task_id", String(32)),
    #: Revisions the user approved (TASK-3801), a JSON list; null when none.
    Column("approved_revisions", Text),
    #: Who approved each and when (TASK-4946): JSON ``{"1": {"by", "at"}}``, ``by``
    #: being ``user`` or a bot's slug. Older approvals are not in it.
    Column("approval_log", Text),
    Index(f"idx_{TABLE_NAME}_user_created", "user_id", "created_at"),
    Index(f"idx_{TABLE_NAME}_opened_live", "opened_at"),
)

RETIRED_TABLE = "playground_retired_blobs"
#: Blobs a revision replaced (TASK-2625). Recorded in the revision's own
#: transaction, so no committed swap can lose track of the old bytes; the
#: sweep deletes each after a grace period, so a read that picked the old key
#: just before the swap still finishes.
retired_blobs = Table(
    RETIRED_TABLE,
    metadata,
    Column("blob_key", String(80), primary_key=True),
    Column("artifact_id", String(40), nullable=False),
    Column("retired_at", DateTime(timezone=True), nullable=False),
    Index(f"idx_{RETIRED_TABLE}_retired", "retired_at"),
)

VERSIONS_TABLE = "playground_versions"
#: Content a revision replaced (TASK-3487), one row per earlier revision. The
#: version owns its blob until the artifact is deleted forever.
versions = Table(
    VERSIONS_TABLE,
    metadata,
    Column("artifact_id", String(40), primary_key=True),
    Column("revision", Integer, primary_key=True),
    Column("author_bot_id", String(64), nullable=False),
    Column("title", String(200), nullable=False),
    Column("note", String(300)),
    Column("kind", String(16), nullable=False),
    Column("mime", String(200), nullable=False),
    Column("filename", String(255)),
    Column("size_bytes", BigInteger, nullable=False),
    Column("blob_key", String(80)),
    Column("inline_content", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

SAVES_TABLE = "playground_saves"
#: ``data`` is one JSON object of strings; ``version`` goes up by one with each save.
#: ``writers`` is the last windows that saved, newest last: ``[client, seq, version]``.
saves = Table(
    SAVES_TABLE,
    metadata,
    Column("artifact_id", String(40), primary_key=True),
    Column("version", Integer, nullable=False),
    Column("data", Text, nullable=False),
    Column("writers", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
MAX_WRITERS = 20
#: Characters one page may keep, keys and values together. The viewer tells the
#: page the same limit (BawtHub ``savedPage.ts``).
MAX_SAVED_CHARS = 1_000_000

#: Columns safe to return to any reader: never content or the view token.
PUBLIC_COLUMNS = (
    "id", "user_id", "sender_bot_id", "title", "note", "kind", "mime", "filename",
    "size_bytes", "created_at", "opened_at", "expired_at", "archived_at", "trashed_at",
    "revision", "updated_at", "revised_by_bot_id", "task_id",
    "approved_revisions", "approval_log",
)
VERSION_COLUMNS = ("revision", "author_bot_id", "title", "note", "kind", "mime", "filename",
                   "size_bytes", "created_at")

#: Inbox views. ``None`` (the default list) is the Inbox, so unread counts
#: built from the default list follow the Inbox.
VIEWS = ("inbox", "archive", "trash", "all")
_DATE_COLUMNS = ("created_at", "opened_at", "expired_at", "archived_at", "trashed_at", "updated_at")


def new_artifact_id() -> str:
    """``pg_<ulid>``: sortable by creation time, like media asset ids."""
    ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    return "pg_" + _encode_crockford(ms, 10) + _encode_crockford(
        int.from_bytes(os.urandom(10), "big"), 16)


def blob_key_for(artifact_id: str) -> str:
    return f"{BLOB_PREFIX}{artifact_id}"


def status_of(row: dict[str, Any]) -> str:
    """Read state: ``unopened`` (unread), ``opened`` (read) or ``expired`` (content gone)."""
    if row.get("expired_at") is not None:
        return "expired"
    return "opened" if row.get("opened_at") is not None else "unopened"


def folder_of(row: dict[str, Any]) -> str:
    if row.get("expired_at") is not None:
        return "deleted"
    if row.get("trashed_at") is not None:
        return "trash"
    return "archive" if row.get("archived_at") is not None else "inbox"


def public_view(row: dict[str, Any]) -> dict[str, Any]:
    """The metadata a list or History entry shows; no content."""
    out = {name: row.get(name) for name in PUBLIC_COLUMNS}
    for name in _DATE_COLUMNS:
        value = out[name]
        if isinstance(value, datetime):
            if value.tzinfo is None:  # SQLite drops the zone
                value = value.replace(tzinfo=timezone.utc)
            out[name] = value.isoformat()
    out["revision"] = out["revision"] or 1
    out["approved_revisions"] = json.loads(out["approved_revisions"] or "[]")
    log = json.loads(out.pop("approval_log") or "{}")
    out["approvals"] = [{"revision": n, **log[str(n)]} for n in out["approved_revisions"] if str(n) in log]
    out["status"] = status_of(row)
    out["folder"] = folder_of(row)
    return out


def _now() -> datetime:
    return datetime.now(timezone.utc)


class OpenRefused(Exception):
    """The artifact can't be opened: ``not_found`` or ``expired``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class ReviseRefused(Exception):
    """A revision can't land: ``not_found``, ``trashed`` or ``expired``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class SaveRefused(Exception):
    """A page's save can't land: ``not_found``, ``expired`` or ``too_big``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class PlaygroundStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    # -- write ---------------------------------------------------------------

    def insert(self, row: dict[str, Any]) -> dict[str, Any]:
        values = {**row, "created_at": row.get("created_at") or _now()}
        with self.engine.begin() as conn:
            notify_in_transaction(conn)  # TASK-1184: open mailboxes refresh (topic ``playground``)
            conn.execute(insert(artifacts).values(**values))
        return values

    def revise(self, artifact_id: str, *, user_id: str, bot_id: str,
               values: dict[str, Any]) -> dict[str, Any]:
        """Replace a live artifact's content and bump its revision (TASK-2625).

        Any bot may revise the user's artifact (TASK-3487); ``bot_id`` is
        recorded as ``revised_by_bot_id`` and the original sender stays. The
        replaced content is kept as a version row in the same transaction.
        The artifact becomes unread again, in the Inbox. Raises
        ``ReviseRefused`` with ``not_found`` (also another user's artifact), ``trashed`` or ``expired``.
        """
        c = artifacts.c
        mine = [c.id == artifact_id, c.user_id == user_id]
        with self.engine.begin() as conn:
            current = conn.execute(select(*c).where(*mine).with_for_update()).mappings().first()
            if current is None:
                raise ReviseRefused("not_found")
            if current["expired_at"] is not None:
                raise ReviseRefused("expired")
            if current["trashed_at"] is not None:
                raise ReviseRefused("trashed")
            conn.execute(insert(versions).values(
                artifact_id=artifact_id, revision=current["revision"] or 1,
                author_bot_id=current["revised_by_bot_id"] or current["sender_bot_id"],
                created_at=current["updated_at"] or current["created_at"],
                **{name: current[name] for name in (
                    "title", "note", "kind", "mime", "filename", "size_bytes", "blob_key",
                    "inline_content")}))
            self._retire_pictures(conn, [artifact_id])
            notify_in_transaction(conn)  # open viewers and mailboxes refresh (topic ``playground``)
            row = conn.execute(
                update(artifacts)
                .where(*mine, c.expired_at.is_(None), c.trashed_at.is_(None))
                .values(**values, revision=func.coalesce(c.revision, 1) + 1,
                        updated_at=_now(), revised_by_bot_id=bot_id, opened_at=None,
                        archived_at=None)
                .returning(*c)
            ).mappings().first()
            if row is None:  # unreachable while the row lock is held
                raise ReviseRefused("not_found")
        return dict(row)

    def versions(self, artifact_id: str, user_id: str) -> list[dict[str, Any]] | None:
        """Earlier versions' metadata, oldest first; None when not this user's artifact."""
        if self.get(artifact_id, user_id) is None:
            return None
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(*[versions.c[name] for name in VERSION_COLUMNS])
                .where(versions.c.artifact_id == artifact_id)
                .order_by(versions.c.revision)
            ).mappings().all()
        return [dict(r) for r in rows]

    def version(self, artifact_id: str, user_id: str, revision: int) -> dict[str, Any] | None:
        """One earlier version, readable like a row (``id``, ``blob_key``, ``inline_content``)."""
        if self.get(artifact_id, user_id) is None:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(select(*versions.c).where(
                versions.c.artifact_id == artifact_id, versions.c.revision == revision)
            ).mappings().first()
        return {**dict(row), "id": artifact_id} if row is not None else None

    def saved(self, artifact_id: str) -> tuple[int, dict[str, str]]:
        """What the page saved, with its version; ``(0, {})`` before its first save."""
        with self.engine.connect() as conn:
            return self._saved(conn, artifact_id)

    @staticmethod
    def _saved(conn, artifact_id: str) -> tuple[int, dict[str, str]]:
        row = conn.execute(select(saves.c.version, saves.c.data).where(
            saves.c.artifact_id == artifact_id)).first()
        return (row[0], json.loads(row[1])) if row is not None else (0, {})

    def save(self, artifact_id: str, user_id: str, client: str,
             batches: list[tuple[int, dict[str, str | None]]]) -> tuple[int, dict[str, str | None]]:
        """Set these keys (None removes one), leave the others: the version, and what was set.

        ``client`` is one window, and it numbers its batches. It sends one again
        when it can't tell whether that landed, so a batch numbered no higher than
        the last that did is skipped: by now another window may have changed its
        keys. With none left nothing is set, and the version is where the last landed.
        """
        c = artifacts.c
        with self.engine.begin() as conn:
            # The lock orders saves from several devices, and a save against a deletion.
            live = conn.execute(select(c.expired_at).where(
                c.id == artifact_id, c.user_id == user_id).with_for_update()).first()
            if live is None:
                raise SaveRefused("not_found")
            if live[0] is not None:
                raise SaveRefused("expired")
            version, data = self._saved(conn, artifact_id)
            writers = json.loads(conn.execute(select(saves.c.writers).where(
                saves.c.artifact_id == artifact_id)).scalar() or "[]")
            last, landed = next(((w[1], w[2]) for w in writers if w[0] == client), (0, version))
            fresh = sorted((batch for batch in batches if batch[0] > last), key=lambda batch: batch[0])
            if not fresh:
                return landed, {}
            changes = {key: value for _, batch in fresh for key, value in batch.items()}
            data = {key: value for key, value in {**data, **changes}.items() if value is not None}
            if sum(len(key) + len(value) for key, value in data.items()) > MAX_SAVED_CHARS:
                raise SaveRefused("too_big")
            writers = [w for w in writers if w[0] != client][1 - MAX_WRITERS:] + [[client, fresh[-1][0], version + 1]]
            values = {"version": version + 1, "data": json.dumps(data), "writers": json.dumps(writers),
                      "updated_at": _now()}
            if version:
                conn.execute(update(saves).where(saves.c.artifact_id == artifact_id).values(**values))
            else:
                conn.execute(insert(saves).values(artifact_id=artifact_id, **values))
        return version + 1, changes

    @staticmethod
    def _retire_versions(conn, ids: list[str]) -> None:
        """Content deleted forever: version blobs go to the sweep, rows go now."""
        now = _now()
        rows = conn.execute(select(versions.c.artifact_id, versions.c.blob_key).where(
            versions.c.artifact_id.in_(ids), versions.c.blob_key.is_not(None))).all()
        for artifact_id, blob_key in rows:
            conn.execute(insert(retired_blobs).values(
                blob_key=blob_key, artifact_id=artifact_id, retired_at=now))
        conn.execute(versions.delete().where(versions.c.artifact_id.in_(ids)))
        conn.execute(saves.delete().where(saves.c.artifact_id.in_(ids)))
        PlaygroundStore._retire_pictures(conn, ids)

    @staticmethod
    def retire_sent_by(conn, bot_id: str) -> None:
        """Retire all that a bot's artifacts hold, on the caller's transaction, which deletes their rows."""
        PlaygroundStore._retire_where(conn, artifacts.c.sender_bot_id == bot_id)

    @staticmethod
    def retire_owned_by(conn, user_id: str) -> None:
        """The same for everything in a person's Playground."""
        PlaygroundStore._retire_where(conn, artifacts.c.user_id == user_id)

    @staticmethod
    def _retire_where(conn, chosen) -> None:
        c, now = artifacts.c, _now()
        rows = conn.execute(select(c.id, c.blob_key).where(chosen).with_for_update()).all()
        for artifact_id, blob_key in rows:
            if blob_key is not None:
                conn.execute(insert(retired_blobs).values(
                    blob_key=blob_key, artifact_id=artifact_id, retired_at=now))
        PlaygroundStore._retire_versions(conn, [row[0] for row in rows])

    @staticmethod
    def _retire_pictures(conn, ids: list[str]) -> None:
        """Their saved pictures, the only blobs recorded with a day still to come, go now."""
        now, c = _now(), retired_blobs.c
        conn.execute(update(retired_blobs).where(c.artifact_id.in_(ids), c.retired_at > now).values(retired_at=now))

    def picture_key(self, artifact_id: str, prefix: str) -> str | None:
        """The blob key of a saved picture whose key starts with ``prefix``."""
        c = retired_blobs.c
        with self.engine.connect() as conn:
            return conn.execute(select(c.blob_key).where(
                c.artifact_id == artifact_id, c.blob_key.startswith(prefix, autoescape=True),
                c.retired_at > _now()).limit(1)).scalar()

    def record_picture(self, artifact_id: str, revision: int, blob_key: str, keep_until: datetime) -> bool:
        """Record a picture about to be saved; False when that revision is no longer the live one."""
        c = artifacts.c
        with self.engine.begin() as conn:
            # The lock orders this against a revision or a deletion, which retire what is recorded.
            live = conn.execute(select(c.revision).where(
                c.id == artifact_id, c.expired_at.is_(None)).with_for_update()).first()
            if live is None or (live[0] or 1) != revision:
                return False
            kept = conn.execute(update(retired_blobs).where(retired_blobs.c.blob_key == blob_key)
                                .values(retired_at=keep_until)).rowcount
            if not kept:
                conn.execute(insert(retired_blobs).values(
                    blob_key=blob_key, artifact_id=artifact_id, retired_at=keep_until))
        return True

    def retired_before(self, cutoff: datetime, limit: int = 500) -> list[str]:
        """Retired blob keys past their grace period (the sweep's work list)."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(retired_blobs.c.blob_key)
                .where(retired_blobs.c.retired_at < cutoff)
                .order_by(retired_blobs.c.retired_at)
                .limit(limit)
            ).all()
        return [r[0] for r in rows]

    def forget_retired(self, blob_key: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(retired_blobs.delete().where(retired_blobs.c.blob_key == blob_key))

    def open(self, artifact_id: str, user_id: str) -> tuple[dict[str, Any], str]:
        """Open (or reopen) a live artifact; returns it and its view token.

        The first open sets ``opened_at`` (new -> seen) and the token; later
        opens keep both, so windows that already show it can still read it.
        A deleted artifact raises ``OpenRefused("expired")``.
        """
        mine = and_(artifacts.c.id == artifact_id, artifacts.c.user_id == user_id)
        with self.engine.begin() as conn:
            notify_in_transaction(conn)  # TASK-1184: open mailboxes refresh (topic ``playground``)
            row = conn.execute(
                update(artifacts)
                .where(mine, artifacts.c.expired_at.is_(None))
                .values(opened_at=func.coalesce(artifacts.c.opened_at, _now()),
                        view_token_hash=func.coalesce(artifacts.c.view_token_hash, secrets.token_hex(32)))
                .returning(*artifacts.c)
            ).mappings().first()
        if row is not None:
            return dict(row), row["view_token_hash"]
        if self.get(artifact_id, user_id) is None:
            raise OpenRefused("not_found")
        raise OpenRefused("expired")

    def mark_expired(self, artifact_id: str, user_id: str | None = None, *,
                     in_trash: bool = False, trashed_before: datetime | None = None,
                     ) -> tuple[dict[str, Any] | None, bool]:
        """Expire one artifact's content in the database; idempotent.

        ``in_trash``/``trashed_before`` are checked in the same UPDATE, so a
        concurrent restore can never be overwritten. Returns ``(row, changed)``:
        the row (None when no such artifact exists for this user) and whether
        this call performed the transition.
        """
        cond = [artifacts.c.id == artifact_id]
        if user_id is not None:
            cond.append(artifacts.c.user_id == user_id)
        guard = [artifacts.c.expired_at.is_(None)]
        if in_trash or trashed_before is not None:
            guard.append(artifacts.c.trashed_at.is_not(None))
        if trashed_before is not None:
            guard.append(artifacts.c.trashed_at < trashed_before)
        with self.engine.begin() as conn:
            notify_in_transaction(conn)  # TASK-1184: open mailboxes refresh (topic ``playground``)
            changed = conn.execute(
                update(artifacts)
                .where(*cond, *guard)
                .values(expired_at=_now(), inline_content=None, view_token_hash=None)
            ).rowcount > 0
            if changed:
                self._retire_versions(conn, [artifact_id])
            row = conn.execute(select(*artifacts.c).where(*cond)).mappings().first()
        return (dict(row) if row is not None else None), changed

    def clear_blob_key(self, artifact_id: str, blob_key: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(artifacts)
                         .where(artifacts.c.id == artifact_id, artifacts.c.blob_key == blob_key)
                         .values(blob_key=None))

    def set_state(self, artifact_id: str, user_id: str, action: str) -> dict[str, Any] | None:
        """Apply a mailbox action to a live artifact; None when not found.

        ``read``/``unread``, ``archive``/``unarchive``, ``trash``/``restore``.
        Idempotent; a content-gone row is returned unchanged.
        """
        values = self._state_values(action)
        mine = [artifacts.c.id == artifact_id, artifacts.c.user_id == user_id]
        with self.engine.begin() as conn:
            notify_in_transaction(conn)
            conn.execute(update(artifacts).where(*mine, artifacts.c.expired_at.is_(None)).values(**values))
            row = conn.execute(select(*artifacts.c).where(*mine)).mappings().first()
        return dict(row) if row is not None else None

    def approve(self, artifact_id: str, user_id: str, revision: int, *, by: str | None = None,
                correct: bool = False) -> dict[str, Any] | None:
        """Record that ``revision`` is approved; None when not found.

        ``by`` is who approved it, ``user`` or a bot's slug; None when unknown.
        The first approval keeps its name, unless ``correct`` says it was really
        someone else's (TASK-4946: the user's yes, first recorded as a bot's).

        Approving the latest revision also archives the artifact (TASK-4547);
        an earlier one's approval leaves the newer one waiting in the Inbox.
        Idempotent: approving again changes nothing, so an artifact the user
        moved back to the Inbox stays there. Other approved revisions stay
        approved. A revision the artifact never had raises ``ValueError``; a
        content-gone row is returned unchanged.
        """
        mine = [artifacts.c.id == artifact_id, artifacts.c.user_id == user_id]
        with self.engine.begin() as conn:
            row = conn.execute(select(*artifacts.c).where(*mine).with_for_update()).mappings().first()
            if row is None or row["expired_at"] is not None:
                return dict(row) if row is not None else None
            if not 1 <= revision <= (row["revision"] or 1):
                raise ValueError("unknown_revision")
            approved = set(json.loads(row["approved_revisions"] or "[]"))
            log = json.loads(row["approval_log"] or "{}")
            new = revision not in approved
            if not new and not (correct and by and log.get(str(revision), {}).get("by") != by):
                return dict(row)
            values = {"approved_revisions": json.dumps(sorted(approved | {revision}))}
            if by:
                values["approval_log"] = json.dumps({**log, str(revision): {"by": by, "at": _now().isoformat()}})
            if new and revision == (row["revision"] or 1):
                values["archived_at"] = row["archived_at"] or _now()
            notify_in_transaction(conn)
            conn.execute(update(artifacts).where(*mine).values(**values))
        return {**row, **values}

    @staticmethod
    def _state_values(action: str) -> dict[str, Any]:
        now = _now()
        return {
            "read": {"opened_at": func.coalesce(artifacts.c.opened_at, now)},
            "unread": {"opened_at": None},
            "archive": {"archived_at": func.coalesce(artifacts.c.archived_at, now)},
            "unarchive": {"archived_at": None},
            "trash": {"trashed_at": func.coalesce(artifacts.c.trashed_at, now)},
            "restore": {"trashed_at": None},
        }[action]

    def batch(self, user_id: str, view: str, ids: list[str], action: str) -> dict[str, str] | None:
        """Return blobs to remove after commit, or None for a stale selection."""
        if action == "delete" and view != "trash":
            return None
        values = (dict(expired_at=_now(), inline_content=None, view_token_hash=None)
                  if action == "delete" else self._state_values(action))
        c = artifacts.c
        blobs = {}
        with self.engine.begin() as conn:
            # Bound SQL parameter counts without splitting the transaction.
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                rows = conn.execute(
                    update(artifacts).where(c.user_id == user_id, c.id.in_(chunk), *self._folder(view))
                    .values(**values).returning(c.id, c.blob_key)
                ).all()
                if len(rows) != len(chunk):
                    conn.rollback()
                    return None
                if action == "delete":
                    blobs.update((key, blob) for key, blob in rows if blob)
                    self._retire_versions(conn, chunk)
            notify_in_transaction(conn)
        return blobs

    @staticmethod
    def _folder(view: str):
        c = artifacts.c
        if view == "trash":
            return [c.trashed_at.is_not(None), c.expired_at.is_(None)]
        if view in ("inbox", "archive"):
            archived = c.archived_at.is_(None) if view == "inbox" else c.archived_at.is_not(None)
            return [archived, c.trashed_at.is_(None), c.expired_at.is_(None)]
        if view == "all":
            return []
        raise ValueError("Invalid folder")

    def trashed_before(self, cutoff: datetime) -> list[str]:
        """Live artifacts trashed before ``cutoff`` (the purge's work list)."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(artifacts.c.id)
                .where(artifacts.c.trashed_at.is_not(None), artifacts.c.trashed_at < cutoff,
                       artifacts.c.expired_at.is_(None))
            ).all()
        return [r[0] for r in rows]

    def gone(self) -> dict[str, str]:
        """Artifacts in Trash or deleted forever, each with its user."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(artifacts.c.id, artifacts.c.user_id)
                .where(or_(artifacts.c.trashed_at.is_not(None), artifacts.c.expired_at.is_not(None)))
            ).all()
        return {artifact_id: user_id for artifact_id, user_id in rows}

    def pending_blob_deletes(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(artifacts.c.id, artifacts.c.blob_key)
                .where(artifacts.c.expired_at.is_not(None), artifacts.c.blob_key.is_not(None))
                .limit(limit)
            ).mappings().all()
        return [dict(r) for r in rows]

    # -- read ----------------------------------------------------------------

    def get(self, artifact_id: str, user_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(*artifacts.c).where(
                artifacts.c.id == artifact_id, artifacts.c.user_id == user_id)).mappings().first()
        return dict(row) if row is not None else None

    def viewable(self, artifact_id: str, user_id: str, token: str) -> dict[str, Any] | None:
        """The live row when ``token`` is its view token; None otherwise."""
        row = self.get(artifact_id, user_id)
        if row is None or row["expired_at"] is not None or not row["view_token_hash"]:
            return None
        if not hmac.compare_digest(row["view_token_hash"].encode(), (token or "").encode()):
            return None
        return row

    def list(self, user_id: str, *, bot_id: str | None = None, status: str | None = None,
             view: str | None = None, query: str | None = None,
             limit: int | None = 200, selection: bool = False) -> list[dict[str, Any]]:
        """Newest first. ``view`` defaults to the Inbox; ``query`` matches
        title, note and sender, case-insensitively."""
        c = artifacts.c
        columns = ("id", "opened_at") if selection else PUBLIC_COLUMNS
        q = select(*[c[name] for name in columns]).where(c.user_id == user_id, *self._folder(view or "inbox"))
        if bot_id:
            q = q.where(c.sender_bot_id == bot_id)
        if status == "unopened":
            q = q.where(c.opened_at.is_(None), c.expired_at.is_(None))
        elif status == "expired":
            q = q.where(c.expired_at.is_not(None))
        if query:
            like = "%" + query.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            q = q.where(or_(func.lower(c.title).like(like, escape="\\"),
                            func.lower(func.coalesce(c.note, "")).like(like, escape="\\"),
                            func.lower(c.sender_bot_id).like(like, escape="\\")))
        q = q.order_by(func.coalesce(c.updated_at, c.created_at).desc(), c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings().all()]

    def readable(self, user_id: str, bots: frozenset[str], *, words: list[str] | None = None,
                 artifact_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Inbox and Archive items a bot may read, newest first (TASK-3948).

        ``bots`` are the senders the caller may read; the last reviser must be
        one of them too, since the content is theirs. Every word must match the
        title, note or sender.
        """
        c = artifacts.c
        q = select(*[c[name] for name in PUBLIC_COLUMNS]).where(
            c.user_id == user_id, c.trashed_at.is_(None), c.expired_at.is_(None),
            c.sender_bot_id.in_(bots),
            or_(c.revised_by_bot_id.is_(None), c.revised_by_bot_id.in_(bots)))
        if artifact_id is not None:
            q = q.where(c.id == artifact_id)
        for word in words or ():
            q = q.where(or_(*[func.lower(func.coalesce(col, "")).contains(word.lower(), autoescape=True)
                              for col in (c.title, c.note, c.sender_bot_id)]))
        q = q.order_by(func.coalesce(c.updated_at, c.created_at).desc(), c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings().all()]

    def senders(self, user_id: str) -> list[str]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(artifacts.c.sender_bot_id, func.max(artifacts.c.created_at).label("last"))
                .where(artifacts.c.user_id == user_id)
                .group_by(artifacts.c.sender_bot_id)
                .order_by(func.max(artifacts.c.created_at).desc())
            ).all()
        return [r[0] for r in rows]
