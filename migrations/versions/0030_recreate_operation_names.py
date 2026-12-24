"""Name the operations that recreate containers ``recreate-*``, and retire the service plan (TASK-3994).

Older installs have them as ``reconcile-*-config``. They are renamed in place, keeping operator edits, and so are
the places other operations name them. Job history keeps the name it ran under.

The operation that recreated the app, Crawl4AI and the Claude bridge as one plan moved
credentials out of ``.env`` once. Nothing can run it any more, so its row is deleted the
way the operator would: switched off and hidden, with its history kept.

Every row changed gets a new version, a matching script hash and a history entry.
A development build did this rename at each start without them, so a row whose hash
no longer matches its script is recorded the same way.

Revision ID: 0030_recreate_operation_names
Revises: 0029_deliveries
Create Date: 2026-12-24
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone

from alembic import context, op
from sqlalchemy import inspect, text

revision = "0030_recreate_operation_names"
down_revision = "0029_deliveries"
branch_labels = None
depends_on = None

ACTOR = "system-migration"
RENAMED = {"bawthub.reconcile-prod-config": "bawthub.recreate-prod-frontend"}
#: The service plan, under both names it has had.
RETIRED = {"llm-bawt.cutover-plan", "llm-bawt.recreate-app-crawl4ai-bridge"}
RECONCILE = re.compile(r"^(llm-bawt|bawthub)\.reconcile-(.+)-config$")
NAMING_FIELDS = ("command_script", "args_schema_json", "args_defaults_json")
FIELDS = ("slug", "title", "approval_prompt_prefix", *NAMING_FIELDS)


def new_slug(slug: str) -> str | None:
    match = RECONCILE.match(slug)
    return RENAMED.get(slug) or (f"{match[1]}.recreate-{match[2]}" if match else None)


def new_wording(value: str | None, suffix: str) -> str | None:
    """"Reconcile X configuration[ with ...]" becomes "Recreate X ..."."""
    if not value:
        return value
    value = re.sub(r"^Reconcile (.*?) configuration with", r"Recreate \1 with", value)
    return re.sub(r"^Reconcile (.*) configuration$", lambda m: f"Recreate {m[1]}{suffix}", value)


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0030_recreate_operation_names reads the operations; run it online, not with --sql")
    conn = op.get_bind()
    if not inspect(conn).has_table("ops_operations"):
        return
    rows = conn.execute(text(
        f"SELECT id, version, script_hash, soft_deleted_at, {', '.join(FIELDS)}"
        " FROM ops_operations ORDER BY slug FOR UPDATE"
    )).mappings().all()
    taken = {row["slug"] for row in rows}
    renames = {old: new for old in taken if (new := new_slug(old)) and new not in taken}
    slugs = (taken - set(renames)) | set(renames.values())

    def current(match: re.Match[str]) -> str:
        new = new_slug(match[1])
        return f'"{new}"' if new in slugs and match[1] not in slugs else match[0]

    for row in rows:
        values = {field: row[field] for field in FIELDS}
        if row["slug"] in renames:
            values["slug"] = renames[row["slug"]]
            values["title"] = new_wording(row["title"], " (same image, current config)")
            values["approval_prompt_prefix"] = new_wording(row["approval_prompt_prefix"], "")
        for field in NAMING_FIELDS:
            values[field] = re.sub(r'"([^"\s]+)"', current, row[field]) if row[field] else row[field]
        script_hash = hashlib.sha256((values["command_script"] or "").encode()).hexdigest()
        retire = row["slug"] in RETIRED and row["soft_deleted_at"] is None
        if (not retire and script_hash == row["script_hash"]
                and all(values[field] == row[field] for field in FIELDS)):
            continue
        values.update(script_hash=script_hash, version=row["version"] + 1)
        if retire:
            values.update(enabled=False, soft_deleted_at=datetime.now(timezone.utc))
        _save(conn, row, values)

    # An install that never proposed a catalog edit has no proposals table.
    tables = ["ops_operation_revisions"]
    if inspect(conn).has_table("ops_catalog_proposals"):
        tables.append("ops_catalog_proposals")
    for table in tables:
        for old, new in renames.items():
            conn.execute(text(f"UPDATE {table} SET operation_slug = :new WHERE operation_slug = :old"),
                         {"old": old, "new": new})


def _save(conn, row, values: dict) -> None:
    assignments = ", ".join(f"{field} = :{field}" for field in values)
    conn.execute(text(f"UPDATE ops_operations SET {assignments}, updated_at = now(), updated_by = :actor"
                      " WHERE id = :id"), {**values, "id": row["id"], "actor": ACTOR})
    snapshot = conn.execute(text("SELECT snapshot_json FROM ops_operation_revisions WHERE operation_id = :id"
                                 " ORDER BY version DESC LIMIT 1"), {"id": row["id"]}).scalar()
    if snapshot is None:  # a row from before history was kept
        return
    conn.execute(text(
        "INSERT INTO ops_operation_revisions (id, operation_id, operation_slug, version, snapshot_json, actor,"
        " recorded_at) VALUES (:rid, :id, :slug, :version, :snapshot, :actor, now())"),
        {"rid": uuid.uuid4().hex, "id": row["id"], "slug": values["slug"], "version": values["version"],
         "snapshot": json.dumps({**json.loads(snapshot), **values, "updated_by": ACTOR},
                                sort_keys=True, separators=(",", ":"), default=datetime.isoformat),
         "actor": ACTOR})


def downgrade() -> None:
    # The new names stay. An older release runs with them, and adds its own old-named rows switched off.
    pass
